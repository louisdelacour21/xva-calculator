"""Public demo: the guided desk first, the full workstation one tab away.

  streamlit run app.py"""
import streamlit as st

st.navigation([st.Page("app_enterprise.py", title="Desk", icon=":material/account_balance:", default=True),
               st.Page("app_workstation.py", title="Workstation", icon=":material/tune:", url_path="workstation")],
              position="top").run()
st.divider()
st.caption("Built by [louisdelacour21](https://louisdelacour21.github.io/) · "
           "[Source code and validation report](https://github.com/louisdelacour21/xva-calculator) · "
           "All market data is public (ECB) or synthetic.")
