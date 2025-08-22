
from __future__ import annotations
import os
import json
import textwrap
from dataclasses import dataclass
from typing import List, Optional, Dict, Any

import streamlit as st
from pydantic import BaseModel, Field, HttpUrl, conlist, conint, confloat

# --- Portia SDK imports (per docs) ---
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv(), override=True)

from portia import (
    Config,
    LLMProvider,
    Portia,
    StorageClass,
    DefaultToolRegistry,
    PortiaToolRegistry,
    McpToolRegistry,
)
from portia.plan import Plan, PlanBuilder
from portia.open_source_tools.calculator_tool import CalculatorTool
from portia.open_source_tools.search_tool import SearchTool


# ======================
# Pydantic JSON Schemas
# ======================
class EvidenceItem(BaseModel):
    title: str
    url: HttpUrl
    snippet: str
    source_type: str = Field(description="e.g., YC RFS, competitor, forum, gov report")
    published: Optional[str] = Field(default=None, description="ISO date or text date if known")


class ProblemExistenceOutput(BaseModel):
    problem_exists: bool
    signals_for: List[EvidenceItem]
    signals_against: List[EvidenceItem]
    categories: List[str]
    freshness_ok: bool
    summary: str
    confidence: confloat(ge=0.0, le=1.0)


class MarketNumber(BaseModel):
    label: str
    value: float
    unit: str
    source: Optional[HttpUrl] = None


class MarketSizingOutput(BaseModel):
    method: str  # bottom_up | top_down | hybrid
    tam: MarketNumber
    sam: MarketNumber
    som: MarketNumber
    assumptions: Dict[str, Any]
    unit_economics: Dict[str, Any]
    sensitivity: Dict[str, Any]
    sources: conlist(HttpUrl, min_length=1)
    summary: str
    confidence: confloat(ge=0.0, le=1.0)


class DecisionVerdict(str):
    # not a Pydantic Enum to keep it simple here
    # Expected values: "Go" | "Partial" | "No-Go"
    pass


class DecisionOutput(BaseModel):
    verdict: str
    executive_summary: str
    why: str
    risks: List[str]
    suggestions: List[str]
    evidence_links: List[HttpUrl]
    confidence: confloat(ge=0.0, le=1.0)


class PitchDeckSlide(BaseModel):
    title: str
    bullets: List[str]


class PitchDeckOutput(BaseModel):
    slides: conlist(PitchDeckSlide, min_length=8, max_length=14)
    notes: Optional[str] = None


# ======================
# Portia setup & helpers
# ======================
@dataclass
class AppConfig:
    use_cloud_registry: bool = True  # If True, use Portia cloud tool registry (requires PORTIA_API_KEY)
    model_planner: str = "google/gemini-2.0-flash"
    model_reasoner: str = "google/gemini-2.0-flash"
    storage: StorageClass = StorageClass.MEMORY


def make_portia(config: AppConfig) -> Portia:
    """Create a Portia instance using Gemini 2.0 Flash and default/open-source tools.
    Per docs you can override models with provider/model strings.
    """
    load_dotenv()

    # Explicit config override to Google with model overrides
    pconfig = Config.from_default(
        llm_provider=LLMProvider.GOOGLE,
        storage_class=config.storage,
        model_overrides={
            "planner": config.model_planner,
            "reasoner": config.model_reasoner,
            # You can also override "summarizer" and specific tool model names if needed
        },
    )

    # Choose tool registry
    tools = []
    # Open-source utilities
    tools.extend([
        CalculatorTool(),
        SearchTool(),  # Tavily search (requires TAVILY_API_KEY)
        # PDFReaderTool(),
    ])


    return Portia(config=pconfig, tools=tools)


# ======================
# Agent Plans & Runners
# ======================
# A) Problem‑Existence Agent

def plan_problem_existence(portia: Portia, idea: str) -> Plan:
    """Let Portia plan the research workflow. Attach a structured output schema for the summarizer.
    We bias the planner to use Search and LLM summarization.
    """
    # Optionally provide example plans or restrict tools via a filtered registry.
    plan = portia.plan(
        f"""
        Validate if the following startup idea maps to a real, current problem today.
        Idea: {idea}
        Steps:
        - Use web search to find recent (<= 12 months) evidence of the problem in YC RFS, Paul Graham essays, Substack, GitHub issues, forums, government reports, and products/competitors trying to solve it.
        - Separate signals into FOR (problem exists) and AGAINST (overserved/bad idea checklists).
        - Extract titles, URLs, short snippets, date if available, and tag each source type.
        - Conclude with a boolean problem_exists, freshness_ok, categories, a short summary and confidence 0..1.
        Return strictly JSON matching the ProblemExistenceOutput schema.
        """,
        structured_output_schema=ProblemExistenceOutput,
    )
    return plan


def run_problem_existence(portia: Portia, plan: Plan) -> ProblemExistenceOutput:
    pr = portia.run_plan(plan)
    # The summarizer coerces final_output into our schema
    return ProblemExistenceOutput.model_validate(pr.outputs.final_output.value)


# B) Market‑Sizing Agent

def plan_market_sizing(portia: Portia, idea: str, target_region: str = "global") -> Plan:
    return portia.plan(
        f"""
        For the startup idea below, compute market sizes TAM, SAM, SOM using bottom‑up (preferred) and fall back to top‑down if needed.
        Include unit economics and a simple +/- 20% sensitivity.
        Always show sources and explicit formulas.
        Target region: {target_region}
        Idea: {idea}
        Output strictly as MarketSizingOutput JSON.
        """,
        structured_output_schema=MarketSizingOutput,
    )


def run_market_sizing(portia: Portia, plan: Plan) -> MarketSizingOutput:
    pr = portia.run_plan(plan)
    return MarketSizingOutput.model_validate(pr.outputs.final_output.value)


# C) Decision & Synthesis Agent

def plan_decision(portia: Portia, idea: str, a: ProblemExistenceOutput, b: MarketSizingOutput) -> Plan:
    a_json = a.model_dump()
    b_json = b.model_dump()
    return portia.plan(
        f"""
        Merge these two agent results and produce a verdict.
        Inputs:
        ProblemExistence: {json.dumps(a_json)}
        MarketSizing: {json.dumps(b_json)}

        Score feasibility, novelty, and go‑to‑market risk. Map to one of: Go, Partial, No‑Go.
        Produce: executive summary, why/why‑not, 3–5 crisp suggestions, evidence pack (linked sources), and confidence 0..1.
        Output strictly as DecisionOutput JSON.
        """,
        structured_output_schema=DecisionOutput,
    )


def run_decision(portia: Portia, plan: Plan) -> DecisionOutput:
    pr = portia.run_plan(plan)
    return DecisionOutput.model_validate(pr.outputs.final_output.value)


# D) Optional Pitch‑Deck Agent

def plan_pitch_deck(portia: Portia, idea: str, decision: DecisionOutput, markets: MarketSizingOutput) -> Plan:
    return portia.plan(
        f"""
        Create a concise 10–12 slide outline using the decision & market data verbatim for numbers/sources.
        Slides: Title, Problem, Solution, Why Now, Market, Competitors, Product, GTM, Biz Model, Proof/Plan, Team, Ask.
        Use short bullet points. Output strictly as PitchDeckOutput JSON.
        Idea: {idea}
        Decision JSON: {decision.json()}
        Market JSON: {markets.json()}
        """,
        structured_output_schema=PitchDeckOutput,
    )


def run_pitch_deck(portia: Portia, plan: Plan) -> PitchDeckOutput:
    pr = portia.run_plan(plan)
    return PitchDeckOutput.model_validate(pr.outputs.final_output.value)


# ======================
# Streamlit UI
# ======================

def render_sidebar():

    st.sidebar.markdown("---")
    use_cloud = st.sidebar.toggle("Use Portia Cloud Tool Registry", value=True)
    storage_choice = st.sidebar.selectbox(
        "Storage Class", [ "DISK", "MEMORY"], index=0
    )
    storage_map = {
        "CLOUD": StorageClass.CLOUD,
        "DISK": StorageClass.DISK,
        "MEMORY": StorageClass.MEMORY,
    }

    model_name = st.sidebar.text_input(
        "Planner/Reasoner model override",
        value="google/gemini-2.0-flash",
        help="Uses Portia model overrides; keep provider/model format.",
    )

    return AppConfig(
        use_cloud_registry=use_cloud,
        model_planner=model_name,
        model_reasoner=model_name,
        storage=storage_map[storage_choice],
    )


def main():
    st.set_page_config(page_title="Portia Idea Validator", layout="wide")
    st.title("🧪 Portia Idea Validator")
    st.caption("Multi‑agent validation using Portia planning & tools • LLM: Gemini 2.0 Flash")

    cfg = render_sidebar()

    with st.spinner("Initializing Portia…"):
        portia = make_portia(cfg)

    idea = st.text_area(
        "Your startup idea",
        placeholder="e.g., An AI agent that audits Shopify listings for SEO gaps and auto‑fixes them",
        height=100,
    )
    region = st.selectbox("Target region", ["global", "US", "EU", "India", "SEA", "LATAM"])  # tweak as needed

    run_a = st.button("1) Run Problem‑Existence Agent")
    run_b = st.button("2) Run Market‑Sizing Agent")
    run_c = st.button("3) Run Decision & Synthesis")

    st.markdown("---")

    if "A_OUT" not in st.session_state:
        st.session_state.A_OUT = None
    if "B_OUT" not in st.session_state:
        st.session_state.B_OUT = None
    if "C_OUT" not in st.session_state:
        st.session_state.C_OUT = None

    colA, colB = st.columns(2)

    # --- Agent A ---
    with colA:
        st.subheader("A) Problem‑Existence")
        if run_a and idea:
            plan = plan_problem_existence(portia, idea)
            st.expander("Plan A").json(plan.model_dump())
            a_out = run_problem_existence(portia, plan)
            st.session_state.A_OUT = a_out
        if st.session_state.A_OUT:
            st.json(st.session_state.A_OUT.model_dump())

    # --- Agent B ---
    with colB:
        st.subheader("B) Market‑Sizing (TAM/SAM/SOM)")
        if run_b and idea:
            plan = plan_market_sizing(portia, idea, region)
            st.expander("Plan B").json(plan.model_dump())
            b_out = run_market_sizing(portia, plan)
            st.session_state.B_OUT = b_out
        if st.session_state.B_OUT:
            st.json(st.session_state.B_OUT.model_dump())

    st.markdown("---")

    # --- Agent C ---
    st.subheader("C) Decision & Synthesis")
    if run_c and idea and st.session_state.A_OUT and st.session_state.B_OUT:
        plan = plan_decision(portia, idea, st.session_state.A_OUT, st.session_state.B_OUT)
        st.expander("Plan C").json(plan.model_dump())
        c_out = run_decision(portia, plan)
        st.session_state.C_OUT = c_out
    if st.session_state.C_OUT:
        c = st.session_state.C_OUT
        st.json(c.model_dump())

        # Optional D
        if c.verdict in ("Go", "Partial"):
            if st.button("4) Generate Pitch Deck Outline"):
                pplan = plan_pitch_deck(portia, idea, c, st.session_state.B_OUT)
                st.expander("Plan D").json(pplan.model_dump())
                deck = run_pitch_deck(portia, pplan)
                st.session_state["D_OUT"] = deck
        if st.session_state.get("D_OUT"):
            st.subheader("D) Pitch Deck Outline")
            for idx, slide in enumerate(st.session_state["D_OUT"].slides, start=1):
                st.markdown(f"**Slide {idx}. {slide.title}**")
                for b in slide.bullets:
                    st.markdown(f"- {b}")

    st.markdown("---")
    with st.expander("How this works (Portia wiring)"):
        st.markdown(
            """
            - Uses `Portia.plan()` to generate immutable, auditable plans with stepwise tool use.
            - Each agent attaches a **structured_output_schema** so the summarizer coerces final output to Pydantic models.
            - Tools:
                - **SearchTool (Tavily)** for web evidence & market stats
                - **CalculatorTool** for quick math
                - Optionally your **Portia Cloud Tool Registry** (Gmail, Calendar, Slack, GitHub, MCP servers)
            - **Execution hooks**: `StreamlitExecutionHooks` surfaces clarifications (auth prompts, missing inputs) in the UI.
            - **Model override** set to `google/gemini-2.0-flash` for planner & reasoner.
            """
        )


if __name__ == "__main__":
    main()
