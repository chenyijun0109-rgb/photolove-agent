from __future__ import annotations

from langgraph.graph import END, StateGraph

from photo_agent.edit_planner import generate_edit_plans
from photo_agent.evaluator import evaluate_results
from photo_agent.image_analysis import analyze_photo
from photo_agent.image_editor import edit_images
from photo_agent.preference import load_preference
from photo_agent.state import AgentState


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("analyze_photo", _analyze_photo_node)
    graph.add_node("load_preference", _load_preference_node)
    graph.add_node("generate_edit_plans", _generate_edit_plans_node)
    graph.add_node("edit_images", _edit_images_node)
    graph.add_node("evaluate_results", _evaluate_results_node)

    graph.set_entry_point("analyze_photo")
    graph.add_edge("analyze_photo", "load_preference")
    graph.add_edge("load_preference", "generate_edit_plans")
    graph.add_edge("generate_edit_plans", "edit_images")
    graph.add_edge("edit_images", "evaluate_results")
    graph.add_edge("evaluate_results", END)
    return graph.compile()


def run_photo_love_agent(
    image_path: str,
    user_note: str = "",
    text_model: str = "qwen2.5",
    vision_model: str = "llava",
) -> AgentState:
    photo_id = _photo_id_from_path(image_path)
    app = build_graph()
    return app.invoke(
        {
            "photo_id": photo_id,
            "image_path": image_path,
            "user_note": user_note,
            "text_model": text_model,
            "vision_model": vision_model,
            "errors": [],
        }
    )


def _analyze_photo_node(state: AgentState) -> AgentState:
    analysis = analyze_photo(
        state["image_path"],
        state.get("user_note", ""),
        state.get("vision_model", "llava"),
    )
    return {"analysis": analysis}


def _load_preference_node(state: AgentState) -> AgentState:
    return {"preference": load_preference()}


def _generate_edit_plans_node(state: AgentState) -> AgentState:
    plans = generate_edit_plans(
        state.get("analysis", {}),
        state.get("preference", {}),
        state.get("user_note", ""),
        state.get("text_model", "qwen2.5"),
    )
    return {"edit_plans": plans}


def _edit_images_node(state: AgentState) -> AgentState:
    versions = edit_images(
        state["photo_id"],
        state["image_path"],
        state.get("edit_plans", []),
    )
    return {"output_versions": versions}


def _evaluate_results_node(state: AgentState) -> AgentState:
    return {"evaluation": evaluate_results(state.get("output_versions", []))}


def _photo_id_from_path(image_path: str) -> str:
    return image_path.replace("\\", "/").split("/")[-1].split(".")[0]
