"""Shared public headings for the two native Streamlit portals."""

import streamlit as st


def portal_header(title: str) -> None:
    st.title(title)
    st.caption("Intelligent Insurance Lifecycle Platform")
