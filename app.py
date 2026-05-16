from __future__ import annotations

import streamlit as st

from photo_agent.graph import run_photo_love_agent
from photo_agent.storage import Storage


st.set_page_config(page_title="PhotoLove Agent", page_icon="📷", layout="wide")


def main() -> None:
    st.title("PhotoLove Agent")
    st.caption("Local AI photo agent powered by Ollama, LangGraph, and Streamlit.")

    storage = Storage()

    with st.sidebar:
        st.header("Upload")
        uploaded_file = st.file_uploader(
            "Choose a portrait photo",
            type=["jpg", "jpeg", "png", "webp"],
        )
        user_note = st.text_area(
            "What did she dislike or want?",
            placeholder="例如：她觉得脸有点暗，想要自然清透一点。",
        )
        text_model = st.text_input("Text model", value="qwen2.5")
        vision_model = st.text_input("Vision model", value="llava")
        run_button = st.button("Run Agent", type="primary", use_container_width=True)

        st.divider()
        st.header("Local Data")
        stats = storage.data_stats()
        st.caption(
            f"Uploads: {stats['uploads']} | Outputs: {stats['outputs']} | "
            f"Total: {stats['total_size_mb']} MB"
        )
        with st.expander("Current Preference Memory", expanded=False):
            st.json(storage.load_preference().model_dump())
        keep_recent = st.number_input(
            "Keep recent photos",
            min_value=1,
            max_value=500,
            value=30,
            step=1,
        )
        if st.button("Clean Old Photos", use_container_width=True):
            cleanup = storage.cleanup_keep_recent_photos(keep_recent=int(keep_recent))
            st.success(
                f"Deleted {cleanup['deleted_photos']} photo runs "
                f"and {cleanup['deleted_files']} files."
            )
        if st.button("Clear Image Cache", use_container_width=True):
            cleanup = storage.clear_image_cache()
            st.warning(f"Deleted {cleanup['deleted_files']} image/cache files. Feedback memory kept.")
            st.session_state.pop("current_photo", None)
            st.session_state.pop("last_result", None)
        st.divider()
        st.caption("Memory controls")
        if st.button("Reset Preference Memory", use_container_width=True):
            profile = storage.reset_preference_memory()
            st.warning("Preference profile reset. Feedback history file kept.")
            st.json(profile.model_dump())
        confirm_delete_memory = st.checkbox("Confirm deleting feedback memory")
        if st.button(
            "Delete All Feedback Memory",
            disabled=not confirm_delete_memory,
            use_container_width=True,
        ):
            cleanup = storage.delete_feedback_memory()
            st.error(
                f"Deleted {cleanup['deleted_feedback_files']} feedback files "
                "and reset preference profile."
            )
            st.session_state.pop("last_result", None)

    if not uploaded_file:
        st.info("Upload a photo to start the Stage 1 local agent workflow.")
        return

    photo = _get_or_save_photo(storage, uploaded_file, user_note)

    left, right = st.columns([1, 2])
    with left:
        st.subheader("Original")
        st.image(photo.original_path, use_column_width=True)
        st.write(f"Photo ID: `{photo.id}`")

    if run_button:
        with st.status("PhotoLove Agent is working...", expanded=True) as status:
            st.write("Analyzing photo with Ollama vision model...")
            result = run_photo_love_agent(
                image_path=photo.original_path,
                user_note=user_note,
                text_model=text_model,
                vision_model=vision_model,
            )
            status.update(label="Agent workflow completed", state="complete")
        st.session_state["last_result"] = result

    result = st.session_state.get("last_result")
    if not result:
        return

    with right:
        st.subheader("Agent Analysis")
        st.json(result.get("analysis", {}))

        st.subheader("Edit Plans")
        for plan in result.get("edit_plans", []):
            with st.expander(plan.get("name", "Plan"), expanded=False):
                st.write(plan.get("description", ""))
                st.json(plan.get("operations", {}))

    st.subheader("Edited Versions")
    versions = result.get("output_versions", [])
    if versions:
        columns = st.columns(len(versions))
        for column, version in zip(columns, versions):
            with column:
                st.image(
                    version["output_path"],
                    caption=version["name"],
                    use_column_width=True,
                )
                st.write(version.get("description", ""))

    st.subheader("Evaluation")
    st.json(result.get("evaluation", {}))

    st.subheader("Feedback Memory")
    version_names = [version["name"] for version in versions]
    selected_version = st.selectbox("Favorite version", version_names) if version_names else ""
    feedback_text = st.text_area(
        "Feedback",
        placeholder="例如：这个肤色很好，但不要再锐化了。",
        key="feedback_text",
    )
    if st.button("Save Feedback", disabled=not selected_version):
        selected_operations = _selected_operations(versions, selected_version)
        feedback = storage.save_feedback(
            photo_id=result["photo_id"],
            selected_version=selected_version,
            feedback_text=feedback_text,
            selected_operations=selected_operations,
        )
        st.success("Feedback saved. The next run can use this preference memory.")
        st.json(feedback.model_dump())


def _get_or_save_photo(storage: Storage, uploaded_file, user_note: str):
    upload_key = f"{uploaded_file.name}:{uploaded_file.size}:{user_note}"
    current_photo = st.session_state.get("current_photo")
    if current_photo and current_photo["upload_key"] == upload_key:
        return current_photo["photo"]

    photo = storage.save_upload(uploaded_file, user_note=user_note)
    st.session_state["current_photo"] = {
        "upload_key": upload_key,
        "photo": photo,
    }
    st.session_state.pop("last_result", None)
    return photo


def _selected_operations(versions: list[dict], selected_version: str) -> dict[str, float]:
    for version in versions:
        if version.get("name") == selected_version:
            return version.get("operations", {})
    return {}


if __name__ == "__main__":
    main()
