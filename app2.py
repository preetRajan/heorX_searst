import streamlit as st
import pandas as pd
import gspread
from google.oauth2.service_account import Credentials
import json
import re
from openai import OpenAI
from groq import Groq
import altair as alt
import time
from Bio import Entrez
import xml.etree.ElementTree as ET

# --- Setup & Config ---
st.set_page_config(page_title="heorX - Search Strategy", layout="wide", initial_sidebar_state="expanded")
Entrez.email = "heorx.ai.screener@example.com"  # NCBI requires an email for Entrez API

st.markdown("""
<style>
    .block-container { padding-top: 2rem; padding-bottom: 2rem; font-family: 'Inter', sans-serif; }
    .stButton>button { border-radius: 4px; font-weight: 500; border: 1px solid #dcdcdc; }
    .stTabs [data-baseweb="tab-list"] { gap: 2rem; }
    .stTabs [data-baseweb="tab"] { height: 50px; font-size: 1.15rem; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

st.title("heorX | Search Strategy Engine")

# --- Initialize Session State ---
if "df_extracted" not in st.session_state:
    st.session_state.df_extracted = pd.DataFrame()
if "strategies" not in st.session_state:
    st.session_state.strategies = []
if "hit_counts" not in st.session_state:
    st.session_state.hit_counts = {}
if "generated_criteria" not in st.session_state:
    st.session_state.generated_criteria = {"inclusion": "", "exclusion": ""}
if "gc" not in st.session_state:
    st.session_state.gc = None

# --- Sidebar: Settings ---
with st.sidebar:
    st.header("Configuration")
    
    api_provider = st.selectbox("API Provider", ["OpenAI", "Groq"])
    api_key = st.text_input("API Key", type="password")
    
    if api_provider == "OpenAI":
        model_name = st.selectbox("Model", ["gpt-4o", "gpt-4-turbo", "gpt-3.5-turbo"])
    else:
        model_name = st.selectbox("Model", [
            "llama-3.1-8b-instant", 
            "llama-3.3-70b-versatile",
            "openai/gpt-oss-120b",
            "openai/gpt-oss-20b"
        ])
        
    temperature = st.slider("Temperature", 0.0, 1.0, 0.0)
    
    st.divider()
    
    st.header("Database Connection")
    sheet_url_default = "https://docs.google.com/spreadsheets/d/1VCEapxI1H30xWIJwheUr7sH7fOk7oLdPQmqQWueynG0/edit"
    sheet_url = st.text_input("Google Sheet URL", value=sheet_url_default)
    
    if st.button("Connect & Load Data", use_container_width=True):
        try:
            # Read directly from Streamlit Secrets
            creds_dict = st.secrets["gcp_service_account"]
            
            scopes = [
                "https://www.googleapis.com/auth/spreadsheets",
                "https://www.googleapis.com/auth/drive"
            ]
            creds = Credentials.from_service_account_info(creds_dict, scopes=scopes)
            st.session_state.gc = gspread.authorize(creds)
            st.success("Database linked successfully.")
        except Exception as e:
            st.error(f"Connection Error: {e}")

# --- Helper Functions ---
def get_llm_response(prompt, system_prompt="You are an expert medical librarian and precise data extraction tool."):
    if not api_key:
        st.error("API key is missing.")
        return None
    try:
        if api_provider == "OpenAI":
            client = OpenAI(api_key=api_key)
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}],
                temperature=temperature,
                response_format={"type": "json_object"}
            )
            return response.choices[0].message.content
        else:
            client = Groq(api_key=api_key)
            response = client.chat.completions.create(
                model=model_name,
                messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}],
                temperature=temperature,
                response_format={"type": "json_object"}
            )
            return response.choices[0].message.content
    except Exception as e:
        st.error(f"API Error: {e}")
        return None

# --- Main UI Content ---
tab_strategy, tab_analytics, tab_sync = st.tabs(["**1. Objectives & Strategy**", "**2. Search Analytics & Fetch**", "**3. Sync Extracted Data**"])

# --- TAB 1: Strategy Generation ---
with tab_strategy:
    st.subheader("Define SLR/TLR Objective")
    objective = st.text_area("Research Objective", height=100, placeholder="e.g., Evaluate the efficacy of physical therapy in adult early-onset Parkinson's patients...")
    
    col_str1, col_str2 = st.columns([1, 3])
    with col_str1:
        num_strings = st.number_input("How many search strings to generate?", min_value=1, max_value=10, value=5)
        
    if st.button("Generate Strategy & Boolean Strings", type="primary", help="Uses LLM to generate strict PICOST criteria and PubMed boolean strings."):
        with st.spinner("Generating PICOST Criteria & Boolean Strings..."):
            prompt = f"""
            Based on the following research objective: "{objective}"
            
            TASK 1: Formulate formal Inclusion and Exclusion Criteria strictly using the PICOST framework (Population, Intervention, Comparator, Outcome, Study design, Timeframe).
            Ensure the criteria are in plain English text (NOT nested objects).
            
            TASK 2: Create EXACTLY {num_strings} distinct Boolean search strings for PubMed. 
            They MUST range progressively from very broad (high recall) to highly specific (high precision).
            
            Return ONLY strict JSON format:
            {{
                "inclusion_criteria": "Population: ...\\nIntervention: ...\\nComparator: ...\\nOutcome: ...\\nStudy Design: ...\\nTimeframe: ...",
                "exclusion_criteria": "Population: ...\\nIntervention: ...\\nComparator: ...\\nOutcome: ...\\nStudy Design: ...\\nTimeframe: ...",
                "strategies": [
                    {{"name": "Strategy 1 (Broad)", "string": "..."}},
                    ... up to {num_strings} strategies
                ]
            }}
            """
            resp = get_llm_response(prompt)
            if resp:
                try:
                    res_json = json.loads(resp)
                    st.session_state.generated_criteria["inclusion"] = str(res_json.get("inclusion_criteria", ""))
                    st.session_state.generated_criteria["exclusion"] = str(res_json.get("exclusion_criteria", ""))
                    st.session_state.strategies = res_json.get("strategies", [])
                    st.success("Strategy Generation Complete.")
                except json.JSONDecodeError:
                    st.error("Data parse failure from LLM.")
    
    if st.session_state.strategies:
        st.markdown("### Generated PICOST Strategy")
        col1, col2 = st.columns(2)
        col1.text_area("Inclusion Criteria (PICOST)", st.session_state.generated_criteria["inclusion"], height=200)
        col2.text_area("Exclusion Criteria (PICOST)", st.session_state.generated_criteria["exclusion"], height=200)
        
        st.markdown(f"### {len(st.session_state.strategies)} Boolean Strings")
        for s in st.session_state.strategies:
            st.code(f"{s['name']}:\n{s['string']}", language="text")

# --- TAB 2: Analytics & Execution ---
with tab_analytics:
    st.subheader("PubMed Search Analytics")
    
    if not st.session_state.strategies:
        st.info("Please generate strategies in Tab 1 first.")
    else:
        if st.button("Analyze Hit Counts (PubMed API)", help="Silently queries PubMed to retrieve hit counts."):
            with st.spinner("Querying PubMed for all strategies..."):
                st.session_state.hit_counts = {}
                for strat in st.session_state.strategies:
                    try:
                        handle = Entrez.esearch(db="pubmed", term=strat['string'], retmax=0)
                        record = Entrez.read(handle)
                        handle.close()
                        st.session_state.hit_counts[strat['name']] = int(record['Count'])
                        time.sleep(0.35)
                    except Exception as e:
                        st.session_state.hit_counts[strat['name']] = 0
                        st.error(f"Error querying {strat['name']}: {e}")
                st.success("Hit Count Analysis Complete.")
                
        if st.session_state.hit_counts:
            st.markdown("#### Expected PubMed Results")
            chart_df = pd.DataFrame(list(st.session_state.hit_counts.items()), columns=['Strategy', 'Results'])
            chart = alt.Chart(chart_df).mark_bar(color='#2e7d32').encode(
                x=alt.X('Results:Q', title='Number of Articles'),
                y=alt.Y('Strategy:N', sort=None, title='', axis=alt.Axis(labelLimit=300)),
                tooltip=['Strategy', 'Results']
            ).properties(height=250)
            st.altair_chart(chart, use_container_width=True)
            
        st.markdown("---")
        st.markdown("#### Select & Fetch Articles")
        
        strat_names = [s['name'] for s in st.session_state.strategies]
        
        # Multi-select for downloading multiple strings at once
        selected_strat_names = st.multiselect(
            "Select one or more Strategies to Execute", 
            options=strat_names, 
            default=[strat_names[0]] if strat_names else []
        )
        
        max_results = st.slider("Maximum articles to download PER STRATEGY", min_value=10, max_value=2000, value=100, step=10)
        
        if st.button("Fetch Articles from PubMed", type="primary"):
            if not selected_strat_names:
                st.warning("Please select at least one strategy.")
            else:
                with st.spinner("Fetching articles... Please wait."):
                    all_extracted_data = []
                    
                    for s_name in selected_strat_names:
                        selected_string = next((s['string'] for s in st.session_state.strategies if s['name'] == s_name), "")
                        
                        try:
                            st.info(f"Querying: {s_name}")
                            handle = Entrez.esearch(db="pubmed", term=selected_string, retmax=max_results)
                            record = Entrez.read(handle)
                            handle.close()
                            id_list = record["IdList"]
                            
                            if id_list:
                                batch_size = 100
                                progress_bar = st.progress(0, text=f"Downloading {len(id_list)} articles for {s_name}...")
                                
                                for i in range(0, len(id_list), batch_size):
                                    batch_ids = id_list[i:i+batch_size]
                                    fetch_handle = Entrez.efetch(db="pubmed", id=",".join(batch_ids), retmode="xml")
                                    xml_data = fetch_handle.read()
                                    fetch_handle.close()
                                    
                                    root = ET.fromstring(xml_data)
                                    for article in root.findall(".//PubmedArticle"):
                                        pmid = article.findtext(".//PMID", default="")
                                        title = article.findtext(".//ArticleTitle", default="")
                                        
                                        abstract_texts = article.findall(".//AbstractText")
                                        abstract = " ".join([t.text for t in abstract_texts if t.text])
                                        
                                        year = article.findtext(".//PubDate/Year", default="")
                                        
                                        authors = []
                                        for author in article.findall(".//Author"):
                                            last_name = author.findtext("LastName", default="")
                                            initials = author.findtext("Initials", default="")
                                            if last_name:
                                                authors.append(f"{last_name} {initials}".strip())
                                        authors_str = ", ".join(authors)
                                        
                                        doi = article.findtext(".//ArticleId[@IdType='doi']", default="")
                                        
                                        all_extracted_data.append({
                                            "Study ID": f"PMID-{pmid}",
                                            "Title": title,
                                            "Abstract": abstract,
                                            "Year": year,
                                            "Authors": authors_str,
                                            "DOI": doi,
                                            "Search String": s_name  # Label which strategy found it
                                        })
                                    
                                    progress_bar.progress(min(1.0, (i + batch_size) / len(id_list)))
                                    time.sleep(0.35)
                                    
                                progress_bar.empty()
                        except Exception as e:
                            st.error(f"PubMed API Error for {s_name}: {e}")
                    
                    if all_extracted_data:
                        # Combine and drop duplicates based on PMID
                        df_raw = pd.DataFrame(all_extracted_data)
                        df_clean = df_raw.drop_duplicates(subset=["Study ID"], keep="first")
                        
                        st.session_state.df_extracted = df_clean
                        st.success(f"Successfully downloaded {len(df_clean)} unique articles across {len(selected_strat_names)} strategies!")
                    else:
                        st.warning("No articles found across selected strategies.")

# --- TAB 3: Google Sheets Sync ---
with tab_sync:
    st.subheader("Data Review & Google Sheets Sync")
    if st.session_state.df_extracted.empty:
        st.info("No data extracted yet. Go to Tab 2 to fetch articles.")
    else:
        st.dataframe(st.session_state.df_extracted, use_container_width=True, height=350)
        
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Sync Extracted Data to Google Sheets", type="primary", use_container_width=True):
            if st.session_state.gc:
                with st.spinner("Syncing to Google Cloud..."):
                    try:
                        sheet_id = re.search(r'/d/([a-zA-Z0-9-_]+)', sheet_url).group(1)
                        sh = st.session_state.gc.open_by_key(sheet_id)
                        
                        # 1. Update Title_abstract_screening
                        ws_screening = sh.worksheet("Title_abstract_screening")
                        existing_data = pd.DataFrame(ws_screening.get_all_records())
                        
                        df_new = st.session_state.df_extracted.copy()
                        df_new["AI Decision"] = ""
                        df_new["Rationale"] = ""
                        df_new["Score"] = ""
                        
                        df_combined = pd.concat([existing_data, df_new], ignore_index=True)
                        if "Study ID" in df_combined.columns:
                            df_combined = df_combined.drop_duplicates(subset=["Study ID"], keep="last")
                            
                        df_combined = df_combined.fillna("")
                        
                        # BUG FIX: Cast entirely to string before uploading to prevent APIError [400]
                        df_safe = df_combined.astype(str)
                        
                        ws_screening.clear()
                        ws_screening.update([df_safe.columns.values.tolist()] + df_safe.values.tolist())
                        
                        # 2. Update Inclusion/Exclusion Criteria sheet
                        try:
                            ws_criteria = sh.worksheet("Inclusion/Exclusion Criteria")
                        except:
                            ws_criteria = sh.add_worksheet(title="Inclusion/Exclusion Criteria", rows="100", cols="20")
                            
                        # Use all executed search strings comma separated if multiple
                        executed_strings = ", ".join(df_new["Search String"].unique()) if not df_new.empty else ""
                        
                        crit_df = pd.DataFrame([{
                            "Inclusion Criteria": st.session_state.generated_criteria["inclusion"],
                            "Exclusion Criteria": st.session_state.generated_criteria["exclusion"],
                            "Search String (Keyword)": executed_strings
                        }])
                        
                        old_crit_data = pd.DataFrame(ws_criteria.get_all_records())
                        if not old_crit_data.empty:
                            for col in old_crit_data.columns:
                                if col not in crit_df.columns:
                                    crit_df[col] = old_crit_data[col].iloc[0] if len(old_crit_data) > 0 else ""
                                    
                        # BUG FIX: Cast entirely to string
                        crit_safe = crit_df.astype(str)
                        
                        ws_criteria.clear()
                        ws_criteria.update([crit_safe.columns.values.tolist()] + crit_safe.values.tolist())
                        
                        st.success("Successfully pushed new articles and criteria to Google Sheets!")
                    except Exception as e:
                        st.error(f"Google Sheets Sync Error: {e}")
            else:
                st.warning("Not connected to Google Sheets.")
