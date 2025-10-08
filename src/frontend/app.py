"""
Streamlit frontend for Environmental Health RAG System.
Provides an interactive UI for querying environmental health information.
"""

import streamlit as st
import requests
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
import os

# Page configuration
st.set_page_config(
    page_title="Environmental Health Assistant",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Backend URL
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
PHOENIX_URL = os.getenv("PHOENIX_URL", "http://localhost:6006")
TIMEOUT_DEFAULT = (5, 15)  # light calls (health, stats)
TIMEOUT_LONG = (5, 60)  # heavy calls (query, real-time)

# Custom CSS
st.markdown("""
<style>
    .stAlert {
        border-radius: 10px;
    }
    .source-card {
        background-color: #f0f2f6;
        padding: 10px;
        border-radius: 8px;
        margin: 10px 0;
    }
    .metric-card {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .confidence-high { color: #28a745; }
    .confidence-medium { color: #ffc107; }
    .confidence-low { color: #dc3545; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=60)
def ping_health():
    try:
        r = requests.get(f"{BACKEND_URL}/health", timeout=TIMEOUT_DEFAULT)
        return r.ok, (r.text[:200] if not r.ok else "OK")
    except Exception as e:
        return False, str(e)

ok, msg = ping_health()
st.sidebar.write(f"Backend: {'✅' if ok else '❌'}  \n`{BACKEND_URL}`")
if not ok:
    st.sidebar.error(f"Backend unreachable: {msg}")
    st.stop()


def init_session_state():
    """Initialize session state variables."""
    if 'query_history' not in st.session_state:
        st.session_state.query_history = []
    if 'current_response' not in st.session_state:
        st.session_state.current_response = None
    if 'feedback_given' not in st.session_state:
        st.session_state.feedback_given = set()


def make_api_request(endpoint: str, method: str = "GET", data: Dict = None, timeout=TIMEOUT_DEFAULT) -> Optional[Dict]:
    url = f"{BACKEND_URL}/{endpoint}"
    try:
        if method == "GET":
            response = requests.get(url, params=data, timeout=timeout)
        elif method == "POST":
            response = requests.post(url, json=data, timeout=timeout)
        else:
            raise ValueError(f"Unsupported method: {method}")
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ReadTimeout:
        st.error("The request took too long and timed out. Try again, or disable Query Rewriting / Reranking to speed it up.")
        return None
    except requests.exceptions.RequestException as e:
        st.error(f"API Error: {str(e)}")
        return None


def display_confidence_badge(confidence: float):
    """Display confidence score as a colored badge."""
    if confidence >= 0.8:
        color = "confidence-high"
        label = "High Confidence"
    elif confidence >= 0.5:
        color = "confidence-medium"
        label = "Medium Confidence"
    else:
        color = "confidence-low"
        label = "Low Confidence"
    
    return f'<span class="{color}">🎯 {label} ({confidence:.1%})</span>'


def display_sources(sources: List[Dict]):
    """Display source documents in an organized way."""
    if not sources:
        return
    
    st.subheader("📚 Sources")
    
    for i, source in enumerate(sources, 1):
        with st.expander(f"[{i}] {source.get('source', 'Unknown')} - {source.get('title', 'Untitled')}"):
            col1, col2 = st.columns([3, 1])
            
            with col1:
                st.write(f"**Type:** {source.get('type', 'document')}")
                if source.get('url'):
                    st.write(f"**URL:** {source['url']}")
                st.write("**Excerpt:**")
                st.write(source.get('excerpt', 'No excerpt available'))
            
            with col2:
                if 'citation_number' in source:
                    st.metric("Citation", f"[{source['citation_number']}]")

def main():
    """Main application logic."""
    init_session_state()
    
    # Header
    st.title("🌍 Environmental Health Assistant")
    st.markdown("Get authoritative information about air quality, water quality, and environmental health risks.")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # User context
        st.subheader("Your Context")
        user_location = st.text_input("📍 Location", placeholder="City, State")
        
        health_context = st.multiselect(
            "🏥 Health Considerations",
            ["Asthma", "Elderly", "Children", "Pregnancy", "Heart Condition", "Allergies"]
        )
        
        # Advanced options
        with st.expander("Advanced Options"):
            use_reranking = st.checkbox("Use Document Reranking", value=True)
            use_rewriting = st.checkbox("Use Query Rewriting", value=True)
            top_k = st.slider("Number of Sources", min_value=3, max_value=10, value=5)
        
        st.divider()
        
        # Quick links
        st.subheader("🔗 Quick Links")
        st.markdown(f"[📊 Phoenix Monitoring]({PHOENIX_URL})")
        st.markdown("[📖 API Documentation](/docs)")
        
        # Statistics
        stats = make_api_request("stats")
        if stats:
            st.subheader("📈 System Stats")
            st.metric("Total Queries", stats.get("total_queries", 0))
            st.metric("Avg Rating", f"{stats.get('average_rating', 0):.1f} ⭐")
            st.metric("Helpful %", f"{stats.get('helpful_percentage', 0):.1f}%")
    
    # Main content area
    tab1, tab2, tab3 = st.tabs(["💬 Chat", "📊 Analytics", "📚 Resources"])
    
    with tab1:
        # --- session key for the chat input ---
        if "query_input" not in st.session_state:
            st.session_state["query_input"] = ""

        # --- helper to fill examples BEFORE the input is rendered ---
        def fill_example(example: str):
            st.session_state["query_input"] = example

        # --- examples FIRST (so on_click runs before the input is created) ---
        examples = [
            "What are the health effects of PM2.5 exposure?",
            "What is the water and air quality in Washington, DC?",
            "Is my tap water safe in San Francisco?"
        ]
        st.caption("Try these examples:")
        ex_cols = st.columns(len(examples))
        for i, example in enumerate(examples):
            ex_cols[i].button(
                example,
                key=f"ex_{i}",
                on_click=fill_example,
                args=(example,)
            )

        st.divider()

        # --- SINGLE chat input widget (unique key) ---
        query = st.text_input(
            "Ask about environmental health",
            key="query_input",
            placeholder="Type your question…"
        )

        # --- submit button ---
        submit = st.button("Send", key="send_btn")

        # --- call backend when submitted ---
        if submit and query.strip():
            with st.spinner("🔄 Processing your query..."):
                request_data = {
                    "query": query,
                    "top_k": top_k,
                    "use_reranking": use_reranking,
                    "use_rewriting": use_rewriting,
                    "user_location": user_location or None,
                    "health_context": ", ".join(health_context) if health_context else None,
                }
                response = make_api_request("query", method="POST", data=request_data, timeout=TIMEOUT_LONG)
                if response:
                    st.session_state.current_response = response
                    st.session_state.query_history.append({
                        "query": query,
                        "response": response,
                        "timestamp": datetime.now(),
                    })

        # --- render response (unchanged) ---
        if st.session_state.current_response:
            response = st.session_state.current_response
            st.divider()
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(display_confidence_badge(response["confidence"]), unsafe_allow_html=True)
            with col2:
                st.metric("Response Time", f"{response['generation_time']:.2f}s")
            with col3:
                st.metric("Sources Used", len(response["sources"]))
            st.markdown("### 💡 Answer")
            st.write(response["answer"])
            display_sources(response["sources"])
            # (feedback UI stays as you had it)

            
            # Feedback section
            st.divider()
            st.markdown("### Was this helpful?")
            
            feedback_cols = st.columns([1, 1, 3])
            
            with feedback_cols[0]:
                rating = st.select_slider(
                    "Rating",
                    options=[1, 2, 3, 4, 5],
                    format_func=lambda x: "⭐" * x,
                    value=3
                )
            
            with feedback_cols[1]:
                helpful = st.checkbox("Helpful", value=True)
            
            with feedback_cols[2]:
                comments = st.text_input("Comments (optional)")
            
            if st.button("Submit Feedback"):
                feedback_data = {
                    "query_id": str(hash(response["answer"]))[2:10],
                    "rating": rating,
                    "helpful": helpful,
                    "comments": comments
                }
                
                if make_api_request("feedback", method="POST", data=feedback_data):
                    st.success("Thank you for your feedback!")
                    st.session_state.feedback_given.add(feedback_data["query_id"])

    with tab2:
        st.header("📊 Analytics Dashboard")
        
        if st.session_state.query_history:
            # Query history chart
            st.subheader("Query History")
            
            df_history = pd.DataFrame([
                {
                    "Time": q["timestamp"],
                    "Query": q["query"][:50] + "..." if len(q["query"]) > 50 else q["query"],
                    "Confidence": q["response"]["confidence"],
                    "Response Time": q["response"]["generation_time"]
                }
                for q in st.session_state.query_history
            ])
            
            # Response time trend
            fig = px.line(
                df_history,
                x="Time",
                y="Response Time",
                title="Response Time Trend",
                markers=True
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Confidence distribution
            fig = px.histogram(
                df_history,
                x="Confidence",
                title="Confidence Score Distribution",
                nbins=10
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Query table
            st.dataframe(df_history, use_container_width=True)
        else:
            st.info("No queries yet. Start by asking a question in the Chat tab!")
    
    with tab3:
        st.header("📚 Environmental Health Resources")
        
        resources = {
            "Air Quality": {
                "AirNow": "https://www.airnow.gov/",
                "EPA Air Quality": "https://www.epa.gov/air-quality",
                "CDC Air Quality": "https://www.cdc.gov/air/default.htm"
            },
            "Water Quality": {
                "EPA Water": "https://www.epa.gov/water",
                "Water Quality Portal": "https://www.waterqualitydata.us/",
                "CDC Water": "https://www.cdc.gov/healthywater/"
            },
            "General Resources": {
                "EPA Environmental Topics": "https://www.epa.gov/environmental-topics",
                "CDC Environmental Health": "https://www.cdc.gov/nceh/",
                "NIEHS": "https://www.niehs.nih.gov/"
            }
        }
        
        for category, links in resources.items():
            st.subheader(category)
            cols = st.columns(len(links))
            
            for col, (name, url) in zip(cols, links.items()):
                with col:
                    st.markdown(f"[🔗 {name}]({url})")
        
        st.divider()
        
        st.subheader("Understanding Air Quality Index (AQI)")
        
        aqi_table = pd.DataFrame({
            "AQI Range": ["0-50", "51-100", "101-150", "151-200", "201-300", "301+"],
            "Category": ["Good", "Moderate", "Unhealthy for Sensitive", "Unhealthy", "Very Unhealthy", "Hazardous"],
            "Color": ["🟢", "🟡", "🟠", "🔴", "🟣", "🟤"],
            "Health Message": [
                "Air quality is satisfactory",
                "Acceptable for most",
                "Sensitive groups may experience effects",
                "Everyone may experience effects",
                "Health warnings of emergency conditions",
                "Emergency conditions for entire population"
            ]
        })
        
        st.table(aqi_table)


if __name__ == "__main__":
    main()