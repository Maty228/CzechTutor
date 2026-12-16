
from pathlib import Path

import streamlit as st

from evaluation.tutor.tutor_rating import (
    CRITERIA,
    ERROR_TAGS,
    create_session,
    discover_runs,
    load_ratings,
    read_json,
    save_rating,
)

from evaluation.tutor.tutor_metrics import (
    summarize_ratings,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

EXPERIMENT_ROOT = (
    PROJECT_ROOT / "logs" / "experiments"
)

EVALUATION_ROOT = (
    PROJECT_ROOT / "logs" / "evaluations"
)


st.set_page_config(
    page_title="CzechTutor Evaluator",
    page_icon="🎓",
    layout="wide",
)



def first_unrated(
    items: list[dict],
    ratings: dict,
    start: int = 0,
) -> int:
    """Find the next unrated item, wrapping if needed."""
    for offset in range(len(items)):
        index = (start + offset) % len(items)

        if items[index]["item_id"] not in ratings:
            return index

    return len(items)


def open_session(directory: Path) -> None:
    manifest = read_json(
        directory / "manifest.json"
    )

    ratings = load_ratings(directory)

    st.session_state["active_evaluation"] = str(
        directory
    )

    st.session_state["position"] = first_unrated(
        manifest["items"],
        ratings,
    )

    st.rerun()


def close_session() -> None:
    st.session_state.pop(
        "active_evaluation",
        None,
    )

    st.session_state.pop(
        "position",
        None,
    )

    st.rerun()


def navigate(position: int) -> None:
    st.session_state["position"] = position
    st.rerun()


def render_setup() -> None:
    st.title("CzechTutor Evaluator")

    st.caption(
        "Local research tool for blind human evaluation "
        "of conversational tutor responses."
    )

    st.subheader("Resume evaluation")

    sessions = sorted(
        EVALUATION_ROOT.glob("evaluation_*/manifest.json"),
        reverse=True,
    )

    if sessions:
        existing = {
            path.parent.name: path.parent
            for path in sessions
        }

        labels = {}

        for name, directory in existing.items():
            manifest = read_json(
                directory / "manifest.json"
            )

            rated = len(load_ratings(directory))
            total = len(manifest["items"])

            labels[name] = (
                f"{manifest['evaluator']} | "
                f"{rated}/{total} rated | {name}"
            )

        selected = st.selectbox(
            "Existing evaluation",
            options=list(existing),
            format_func=lambda name: labels[name],
        )

        if st.button("Resume evaluation"):
            open_session(existing[selected])

    else:
        st.info("No previous evaluations.")

    st.divider()
    st.subheader("Create new evaluation")

    runs, warnings = discover_runs(EXPERIMENT_ROOT)

    for warning in warnings:
        st.warning(warning)

    if not runs:
        st.warning(
            "No completed tutor experiments found."
        )
        return

    evaluator = st.text_input(
        "Evaluator ID",
        placeholder="evaluator_01",
    )

    selected_runs = st.multiselect(
        "Experiments to include",
        options=list(runs),
        format_func=lambda key: (
            f"{runs[key]['model']} | "
            f"{runs[key]['prompt_version']} | "
            f"{runs[key]['dataset']} | "
            f"{len(runs[key]['responses'])} replies | "
            f"{runs[key]['run_id']}"
        ),
    )

    total = sum(
        len(runs[key]["responses"])
        for key in selected_runs
    )

    failed = sum(
        runs[key]["failed_cases"]
        for key in selected_runs
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Experiments", len(selected_runs))
    col2.metric("Responses", total)
    col3.metric("Excluded failures", failed)

    st.caption(
        "Responses will be randomized. Model names "
        "and prompt versions will be hidden during rating."
    )

    if st.button(
        "Start blind evaluation",
        type="primary",
        disabled=not evaluator.strip() or total == 0,
    ):
        directory = create_session(
            root=EVALUATION_ROOT,
            evaluator=evaluator.strip(),
            selected_runs={
                key: runs[key]
                for key in selected_runs
            },
        )

        open_session(directory)



def render_conversation(item: dict) -> None:
    st.subheader("Conversation")

    for message in item["history"]:
        role = (
            "user"
            if message["role"] == "user"
            else "assistant"
        )

        with st.chat_message(role):
            st.text(message["content"])

    with st.chat_message("user"):
        st.caption("Current learner message")
        st.text(item["utterance"])

    st.subheader("Anonymous tutor response")

    with st.chat_message("assistant"):
        st.text(item["reply"])

    with st.expander(
        "Gold lexical detection",
        expanded=True,
    ):
        spans = item["detection"]["spans"]

        if not spans:
            st.caption("No lexical substitutions.")

        for span in spans:
            st.text(
                f"{span['text']} → "
                f"{span['czech_equivalent']}"
            )

            language = (
                span["candidate_language"]
                or "Ambiguous"
            )

            st.caption(f"Source language: {language}")

    with st.expander(
        "Expected behavior",
        expanded=True,
    ):
        st.write(item["expectation"])



def render_rating(
    directory: Path,
    manifest: dict,
    item: dict,
    ratings: dict,
    position: int,
) -> None:
    st.subheader("Response quality")

    previous = ratings.get(item["item_id"], {})
    previous_scores = previous.get("scores", {})

    if previous:
        st.success("Previously evaluated")

    st.caption(
        "1 — Very poor | 3 — Acceptable | 5 — Excellent"
    )

    with st.form(
        key=f"rating_{item['item_id']}"
    ):
        scores = {}

        for criterion, (label, description) in (
            CRITERIA.items()
        ):
            options = [1, 2, 3, 4, 5]

            if criterion == "pedagogy":
                options.append("N/A")

            old_value = previous_scores.get(
                criterion
            )

            if (
                criterion in previous_scores
                and old_value is None
            ):
                old_value = "N/A"

            index = (
                options.index(old_value)
                if old_value in options
                else None
            )

            scores[criterion] = st.radio(
                label,
                options=options,
                index=index,
                horizontal=True,
                help=description,
            )

            st.caption(description)

        st.divider()
        st.subheader("Error annotation")

        flags = st.multiselect(
            "Observed problems",
            options=ERROR_TAGS,
            default=previous.get("flags", []),
        )

        notes = st.text_area(
            "Additional notes",
            value=previous.get("notes", ""),
            placeholder=(
                "Describe specific linguistic, "
                "contextual or pedagogical problems."
            ),
            height=100,
        )

        submitted = st.form_submit_button(
            "Save & next",
            type="primary",
        )

    if submitted:
        if any(
            value is None
            for value in scores.values()
        ):
            st.error(
                "Please rate every criterion."
            )
            return

        normalized_scores = {
            key: None if value == "N/A" else value
            for key, value in scores.items()
        }

        save_rating(
            directory=directory,
            item_id=item["item_id"],
            scores=normalized_scores,
            flags=flags,
            notes=notes,
        )

        updated_ratings = load_ratings(directory)

        next_position = first_unrated(
            manifest["items"],
            updated_ratings,
            start=position + 1,
        )

        navigate(next_position)



def render_results(
    manifest: dict,
    ratings: dict,
) -> None:
    st.title("Evaluation results")

    st.success(
        "All responses have been evaluated."
    )

    st.warning(
        "Model identities are now revealed. "
        "Further rating changes are no longer blind."
    )

    summaries = summarize_ratings(
        manifest,
        ratings,
    )

    table = [
        {
            "Model": row["model"],
            "Prompt": row["prompt_version"],
            "Dataset": row["dataset"],
            "Rated": row["rated"],
            "Grammar": row["grammar"],
            "Naturalness": row["naturalness"],
            "Context": row["context"],
            "Pedagogy": row["pedagogy"],
            "Initiative": row["initiative"],
            "Overall": row["overall"],
            "Failed": row["failed_responses"],
            "Run": row["run_id"],
        }
        for row in summaries
    ]

    st.dataframe(
        table,
        hide_index=True,
    )

    st.caption(
        "Compare scores within the same dataset. "
        "Repeated experiment runs are shown separately."
    )

    st.subheader("Detailed error analysis")

    for row in summaries:
        label = (
            f"{row['model']} | "
            f"{row['prompt_version']} | "
            f"{row['dataset']}"
        )

        with st.expander(label):
            st.caption(row["run_id"])

            st.write("Ratings per criterion")

            st.json(row["sample_counts"])

            if row["errors"]:
                error_table = [
                    {
                        "Error": error,
                        "Count": count,
                    }
                    for error, count in sorted(
                        row["errors"].items(),
                        key=lambda pair: pair[1],
                        reverse=True,
                    )
                ]

                st.dataframe(
                    error_table,
                    hide_index=True,
                )
            else:
                st.info("No annotated errors.")

    if st.button("Review previous ratings"):
        navigate(0)



def render_evaluation(directory: Path) -> None:
    manifest = read_json(
        directory / "manifest.json"
    )

    ratings = load_ratings(directory)
    items = manifest["items"]

    position = st.session_state["position"]

    total = len(items)
    completed = len(ratings)

    with st.sidebar:
        st.title("CzechTutor")

        st.caption(
            f"Evaluator: {manifest['evaluator']}"
        )

        st.metric(
            "Evaluated responses",
            f"{completed}/{total}",
        )

        st.progress(completed / total)

        st.divider()

        if position < total:
            st.caption(
                f"Response {position + 1} of {total}"
            )

            if st.button(
                "Previous",
                disabled=position == 0,
            ):
                navigate(position - 1)

            if st.button(
                "Next",
                disabled=position >= total - 1,
            ):
                navigate(position + 1)

            if st.button("Next unrated"):
                navigate(
                    first_unrated(
                        items,
                        ratings,
                        start=position,
                    )
                )

        if completed == total:
            if st.button("View results"):
                navigate(total)

        st.divider()

        if st.button("Exit evaluation"):
            close_session()

        st.caption(
            "Submitted ratings are saved automatically. "
            "Unsaved form changes are not preserved "
            "when navigating."
        )

    if position >= total:
        render_results(
            manifest,
            ratings,
        )
        return

    item = items[position]

    st.title(
        f"Response {position + 1} / {total}"
    )

    st.caption(
        f"{item['case_id']} | {item['category']}"
    )

    conversation_column, rating_column = (
        st.columns([1, 1])
    )

    with conversation_column:
        render_conversation(item)

    with rating_column:
        render_rating(
            directory=directory,
            manifest=manifest,
            item=item,
            ratings=ratings,
            position=position,
        )


def main() -> None:
    active = st.session_state.get(
        "active_evaluation"
    )

    if active is None:
        render_setup()
    else:
        render_evaluation(Path(active))


if __name__ == "__main__":
    main()
