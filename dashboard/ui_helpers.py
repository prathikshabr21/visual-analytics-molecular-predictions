import streamlit as st


def section_heading(title, explanation=None):

    if explanation is None:
        st.subheader(title)
        return

    left, right = st.columns(
        [9, 1],
        vertical_alignment="center"
    )

    with left:
        st.subheader(title)

    with right:
        with st.popover("ⓘ"):
            st.markdown(explanation)


def page_heading(title, explanation=None):

    left, right = st.columns(
        [9, 1],
        vertical_alignment="center"
    )

    with left:
        st.title(title)

    if explanation:
        with right:
            with st.popover("ⓘ"):
                st.markdown(explanation)