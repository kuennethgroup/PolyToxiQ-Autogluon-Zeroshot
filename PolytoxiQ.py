import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px
import plotly.graph_objects as go
import os
import streamlit.components.v1 as components
import requests
import base64
from io import BytesIO
import re
import ast

# Import RDKit for chemical structure rendering and fingerprint generation
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem # Used for Compute2DCoords
    from rdkit.Chem.Draw import rdMolDraw2D # For SVG drawing
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    # st.warning("RDKit is not installed. Install it with: pip install rdkit-pypi") # Moved to main()

# Import PSMILES library for polymer processing
try:
    from psmiles import PolymerSmiles as PS
    PSMILES_AVAILABLE = True
except ImportError:
    PSMILES_AVAILABLE = False
    # st.warning("PSMILES library is not installed. Install it with: pip install psmiles") # Moved to main()

# Import streamlit-ketcher for molecular drawing
try:
    from streamlit_ketcher import st_ketcher
    KETCHER_AVAILABLE = True
except ImportError:
    KETCHER_AVAILABLE = False
    # st.warning("streamlit-ketcher is not installed. Install it with: pip install streamlit-ketcher") # Moved to main()

# Import your config
import config

# --- Page Configuration ---
st.set_page_config(
    page_title="🧬 PolyToxiQ: Polymer Toxicity Prediction Tool",
    page_icon="☣️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Global Model and Data Loading ---
@st.cache_resource
def load_polybert_model():
    """Loads the polyBERT SentenceTransformer model."""
    try:
        model = SentenceTransformer('kuelumbus/polyBERT')
        return model
    except Exception as e:
        st.error(f"Failed to load polyBERT model: {e}")
        return None

@st.cache_data
def load_training_data():
    """Loads the training data with pre-calculated fingerprints."""
    data_path = config.get_data_path()
    try:
        df = pd.read_csv(data_path)
        # Ensure 'fingerprints' column is parsed as actual lists
        df['fingerprints'] = df['fingerprints'].apply(lambda x: ast.literal_eval(x) if isinstance(x, str) else x)
        
        # Rename columns to match expected names in the app
        if 'Tox21_mol_smile' in df.columns: # Renamed based on your CSV image
            df.rename(columns={'Tox21_mol_smile': 'smiles'}, inplace=True)
        elif 'CANONICALISED_SMILES' in df.columns:
            df.rename(columns={'CANONICALISED_SMILES': 'smiles'}, inplace=True)

        if 'LOC' in df.columns: # Assuming 'LOC' is the toxicity level column
            df.rename(columns={'LOC': 'loc'}, inplace=True)

        return df
    except Exception as e:
        st.error(f"Failed to load training data from {data_path}: {e}")
        return pd.DataFrame()

# Commented out: AutoGluon Model Loading (for future DNN replacement)
# @st.cache_resource
# def load_autogluon_model():
#     """Loads the pre-trained AutoGluon model."""
#     model_path = config.get_model_path()
#     try:
#         from autogluon.tabular import TabularPredictor
#         predictor = TabularPredictor.load(model_path)
#         return predictor
#     except Exception as e:
#         st.error(f"Failed to load AutoGluon model from {model_path}: {e}")
#         return None

polybert_model = load_polybert_model()
training_data_df = load_training_data()
# autogluon_predictor = load_autogluon_model() # Commented out

# --- Helper Functions (Chemical Processing & Visualization) ---

def mol_to_svg(mol, width=300, height=300):
    """Converts an RDKit molecule object to an SVG string."""
    if not RDKIT_AVAILABLE or mol is None:
        return "<span>RDKit or valid molecule not available for rendering.</span>"
    try:
        drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
        drawer.drawOptions().addStereoAnnotation = True
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        svg = drawer.GetDrawingText()
        return svg
    except Exception as e:
        # return f"<span>Error rendering molecule: {e}</span>"
        return None # Changed to return None on error

def get_image_download_link(img_data, filename, text):
    """Generates a download link for an image."""
    b64 = base64.b64encode(img_data).decode()
    return f'<a href="data:image/svg+xml;base64,{b64}" download="{filename}">Download Full Analysis Report (CSV)</a>'

def validate_psmiles(psmiles_string):
    """
    Validates a PSMILES string and canonicalizes it using psmiles.
    Returns canonical PS object and RDKit mol, or None and error message.
    """
    if not PSMILES_AVAILABLE:
        return None, None, "PSMILES library not available."
    if not psmiles_string:
        return None, None, "Please enter a PSMILES string."

    # Initial check for presence of two '*'
    if psmiles_string.count('*') != 2:
        return None, None, "PSMILES must contain exactly two '*' characters."
    
    # Try creating a PS object and canonicalizing
    try:
        ps = PS(psmiles_string)
        canonical_ps_obj = ps.canonicalize # This returns a PolymerSmiles object
        
        # Convert the PolymerSmiles object to a string explicitly
        canonical_smiles_str = str(canonical_ps_obj) 
        
        # Validate canonical SMILES with RDKit
        mol = Chem.MolFromSmiles(canonical_smiles_str)
        if mol is None:
            return None, None, "Canonicalized PSMILES resulted in an invalid RDKit molecule. Check structure."
        
        return canonical_ps_obj, mol, None # Return the object and its string representation
    except Exception as e:
        return None, None, f"Error validating or canonicalizing PSMILES: {e}"


def generate_fingerprint(smiles_list, model):
    """Generates polyBERT fingerprints for a list of SMILES strings."""
    if model is None:
        return None, "PolyBERT model not loaded."
    try:
        embeddings = model.encode(smiles_list)
        return embeddings.tolist(), None
    except Exception as e:
        return None, f"Error generating fingerprints: {e}"

def get_atom_counts(smiles_string):
    """Extracts atom symbols and their counts from a SMILES string."""
    atom_counts = {}
    try:
        # Replace [*] with a dummy atom for RDKit parsing if it's a PSMILES
        # Also handle explicit RDKit '*' from some PSMILES if it appears
        mol = Chem.MolFromSmiles(smiles_string.replace('[*]', '[H]').replace('*', '[H]'))
        if mol:
            for atom in mol.GetAtoms():
                symbol = atom.GetSymbol()
                # Ensure we only count actual element symbols
                if symbol != '[H]' and symbol != '*' and not atom.GetIsotope(): # Exclude dummy H and explicit RDKit *
                    atom_counts[symbol] = atom_counts.get(symbol, 0) + 1
    except Exception:
        return {} # Return empty if parsing fails
    return atom_counts

def find_top_n_matches(query_fp, training_df, input_atom_counts, input_atom_types, n=5):
    """
    Finds the top N matching molecules in the training data using cosine similarity,
    filtered by strict atom type and minimum count criteria from the query, and custom sorted.
    """
    if query_fp is None or training_df.empty:
        return [], "Training data not loaded or query fingerprint missing."
    
    if isinstance(query_fp, list):
        query_fp = np.array(query_fp).reshape(1, -1)
    else:
        return [], "Invalid query fingerprint format."

    all_potential_matches = [] # Temporarily store all matches before filtering and sorting

    for index, row in training_df.iterrows():
        try:
            ref_smiles = row.get('smiles', '')
            ref_fp = np.array(row['fingerprints']).reshape(1, -1)
            similarity = cosine_similarity(query_fp, ref_fp)[0][0]
            
            match_atom_counts = get_atom_counts(ref_smiles)
            match_atom_types = set(match_atom_counts.keys())

            is_valid_atom_match = True
            current_matching_atom_count = 0

            # 1. Atom Type Match (Exact): Reference atom types must be EXACTLY the same as input atom types.
            # (No extra types in reference, and all input types must be present)
            if not (input_atom_types == match_atom_types):
                is_valid_atom_match = False

            # 2. Minimum Atom Counts Filter: For each atom type in input, reference must have at least that count
            if is_valid_atom_match: # Only proceed if atom types already match
                for atom_type, input_count in input_atom_counts.items():
                    if atom_type not in match_atom_counts or match_atom_counts[atom_type] < input_count:
                        is_valid_atom_match = False
                        break
                    # Calculate matching_atom_count for sorting: sum of minimums
                    current_matching_atom_count += min(input_count, match_atom_counts[atom_type])

            if is_valid_atom_match:
                match_data = row.to_dict()
                match_data['similarity_score'] = similarity
                match_data['matching_atom_count'] = current_matching_atom_count # Custom sorting key
                all_potential_matches.append(match_data)

        except Exception as e:
            # st.error(f"Error processing row {index} in training data for filtering: {e}. Skipping.") # For debugging data
            continue
            
    # Sort all_potential_matches:
    # Primary key: matching_atom_count (descending) -> higher atomic match first
    # Secondary key: similarity_score (descending) -> higher cosine similarity first
    top_n_matches = sorted(
        all_potential_matches, 
        key=lambda x: (x.get('matching_atom_count', -1), x.get('similarity_score', -1)), 
        reverse=True # Apply reverse for descending order on both keys
    )[:n] 

    return top_n_matches, None

def get_toxicity_level_info(loc):
    """Provides detailed info for each toxicity level."""
    if loc is None:
        loc = "unknown"

    loc = str(loc).lower()
    info = {
        "high": {
            "label": "High Toxicity ☣️ ☣️ ☣️ ☣️ ☣️",
            "color": "#FF4B4B",  # Red
            "description": "As per REACH 2017 Regulation(Article 57 (ANNEX XIV)), The Structure of the input polymer matches with the Tox21 Database enlisted as Highly concenerned Chemicals. This polymer may pose significant health or environmental risks. Proper handling protocols and protective measures are strongly recommended.",
            "recommendations": "⚠️ Always follow safety guidelines when working with this material."
        },
        "medium": {
            "label": "Medium Toxicity ⚠️☣️ ☣️ ☣️",
            "color": "#FFD700", # Gold/Yellow
            "description": "As per REACH 2017 Regulation(Article 57 (ANNEX XIV)), The Structure of the input polymer matches with the Tox21 Database enlisted as Moderately concern  Chemicals. This polymer has moderate toxicity concerns. It requires proper handling and disposal procedures.",
            "recommendations": "⚠️ Basic protective equipment is recommended when working with this material."
        },
        "low": {
            "label": "Low Toxicity ☣️",
            "color": "#5cb85c",  # Green
            "description": "As per REACH 2017 Regulation(Article 57 (ANNEX XIV)), The Structure of the input polymer matches with the Tox21 Database enlisted as low concern Chemicals. This polymer has minimal toxicity concerns under normal usage conditions.",
            "recommendations": "⚠️ Standard laboratory safety practices are recommended as a precaution."
        },
        "unknown": {
            "label": "Toxicity Unknown ❓",
            "color": "#808080", # Grey
            "description": "Toxicity information could not be determined or is not available for the best matching reference.",
            "recommendations": "Proceed with caution. Treat as potentially hazardous until further information is available. Conduct further research or testing."
        }
    }
    return info.get(loc, info["unknown"])

def get_reach_hazard_properties(loc):
    """Provides dummy REACH hazard property info based on LOC."""
    properties = {
        "Carcinogenicity": "Not Fulfilled",
        "Mutagenicity": "Not Fulfilled",
        "Aquatic Toxicity": "Not Fulfilled",
        "STOT (Specific target organ Toxicity)": "Not Fulfilled",
        # "Reproductive Toxicity": "Not Fulfilled",
        # "PBT (Persistent, Bioaccumulative, Toxic)": "Not Fulfilled",
        # "vPvB (very Persistent, very Bioaccumulative)": "Not Fulfilled",
        # "Endocrine Disrupting Properties": "Not Fulfilled",
        # "Respiratory Sensitisation": "Not Fulfilled",
    }
    loc = str(loc).lower()
    if loc == "high":
        properties["Carcinogenicity"] = "Fulfilled"
        properties["Mutagenicity"] = "Fulfilled"
        properties["Aquatic Toxicity"] = "Fulfilled"
        properties["STOT (Specific target organ Toxicity)"] = "Under_investigation"
    elif loc == "medium":
        properties["STOT (Specific target organ Toxicity)"] = "Fulfilled"
        properties["Mutagenicity"] = "Not Fulfilled"
        properties["Carcinogenicity"] = "Not Fulfilled"
        properties["Aquatic Toxicity"] = "Fulfilled"

    return properties

def create_similarity_meter(similarity_score):
    """Creates a Plotly gauge chart for similarity."""
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = similarity_score,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Similarity Score (%)"},
        number = {'font': {'color': "white", 'size': 80}}, # Added this line for visibility
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': 'red'},
                {'range': [50, 80], 'color': 'yellow'},
                {'range': [80, 100], 'color': 'green'}],
            'threshold': {
                'line': {'color': "black", 'width': 4},
                'thickness': 0.75,
                'value': similarity_score}}))
    fig.update_layout(height=250, margin=dict(l=10, r=10, t=50, b=10))
    return fig

def create_similarity_visualization(query_fp, best_match_fp, query_label="Query Polymer FP"):
    """
    Creates a bar chart comparing first few dimensions of two fingerprints.
    """
    if query_fp is None or best_match_fp is None:
        st.info("No fingerprints available for visualization.")
        return

    num_dims = min(len(query_fp), len(best_match_fp), 20) # Show first 20 dimensions
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=[f'Dim {i+1}' for i in range(num_dims)],
        y=query_fp[:num_dims],
        name=query_label,
        marker_color='skyblue'
    ))
    fig.add_trace(go.Bar(
        x=[f'Dim {i+1}' for i in range(num_dims)],
        y=best_match_fp[:num_dims],
        name='Best Match FP',
        marker_color='salmon'
    ))
    fig.update_layout(
        title='Comparison of Query and Best Match Fingerprints (First 20 Dims)',
        xaxis_title='Fingerprint Dimension',
        yaxis_title='Value',
        barmode='group',
        height=400
    )
    return fig

def get_table_download_link(df, filename="report.csv"):
    """Generates a link to download a dataframe as CSV."""
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()  # some strings <-> bytes conversions necessary
    return f'<a href="data:file/csv;base64,{b64}" download="{filename}">Download Full Analysis Report (CSV)</a>'


# --- Main Streamlit Application ---
def main():
    # --- Display warnings for missing libraries here, AFTER set_page_config ---
    if not RDKIT_AVAILABLE:
        st.warning("⚠️ RDKit is not installed. Install it with: `pip install rdkit-pypi`")
    if not PSMILES_AVAILABLE:
        st.warning("⚠️ PSMILES library is not installed. Install it with: `pip install 'psmiles @ git+https://github.com/Ramprasad-Group/psmiles.git'`")
    if not KETCHER_AVAILABLE:
        st.warning("⚠️ streamlit-ketcher is not installed. Install it with: `pip install streamlit-ketcher`")
    # --- END of warnings ---

    st.title("🧬PolyToxiQ: A Polymer Toxicity Prediction Tool ☣️")

    # Initialize session state for analysis results
    if 'analysis_data' not in st.session_state:
        st.session_state.analysis_data = {}
    if 'similarity_results' not in st.session_state:
        st.session_state.similarity_results = None # This will now store a list of top N matches
    # Add session state for real-time structure display
    if 'realtime_canonical_mol_display' not in st.session_state:
        st.session_state.realtime_canonical_mol_display = None
    if 'realtime_canonical_psmiles_str' not in st.session_state:
        st.session_state.realtime_canonical_psmiles_str = ""
    if 'input_psmiles_value_current_run' not in st.session_state: # To track psmiles value across reruns
        st.session_state.input_psmiles_value_current_run = ""


    # Define the 2 tabs for the new structure
    tab_analysis_prediction, tab_info_resources = st.tabs(["✨ Similarity Analysis & Toxiicty Prediction", "📚 Info & Resources"])

    # --- Start of New Tab 1 (Analysis & Prediction) ---
    with tab_analysis_prediction: # This is the new Tab 2
        st.header("📚 Project Information")

        # Project background information (Moved from old Tab 1)
        with st.expander("📚 Project Background & Information", expanded=False):
            st.markdown("""
            ## About This Project
            
            - PolyToxiQ is a web-based tool that enables toxicity prediction of polymers based on their structural fingerprints matching to the Tox21 additive and plasticizes fingerprint. This has been built on deep learning and transfer learning from molecular (Additive) toxicity data (Tox21), 
              the app allows users to input polymer structures via PSMILES strings or drawing tools and receive hazard classification, similarity insights, and downloadable reports.
            - This application predicts the toxicity level of polymers based on their PSMILES string representation using transfer learning techniques and Tox21 molecular fingerprinting.
            - The web app deploys the best-performing model from our deep learning experiments  the Frozen-Layer Fine-Tuned Neural Network, which showed superior results on polymer hazard classification with the best score.
            """)
    with tab_analysis_prediction:
        st.header("Step 1: Draw Your Polymer & Visualize Structures")

        # Option to choose input method
        input_method = st.radio(
            "Choose PSMILES Input Method:",
            ("Draw with Ketcher", "Enter PSMILES Manually"),
            key="input_method_selector"
        )

        # This will hold the input value from Ketcher or Text Area for the current run
        psmiles_input_value = "" 

        col_ketcher, col_viz = st.columns([0.6, 0.4]) 

        with col_ketcher:
            if input_method == "Draw with Ketcher":
                st.write("Draw your polymer structure with two `*` symbols to define the repeating unit.")
                # Pre-fill Ketcher if an example was selected, otherwise use its current state
                ketcher_default = st.session_state.get('example_psmiles_for_input', '')
                if 'ketcher_editor' in st.session_state and st.session_state.ketcher_editor and not ketcher_default:
                     ketcher_default = st.session_state.ketcher_editor # Preserve user's Ketcher drawing if no new example

                psmiles_input_value = st_ketcher(
                    ketcher_default,
                    key="ketcher_editor",
                    # height=450 # Retain original height, as width is not supported
                )
            else: # Enter PSMILES Manually
                st.write("Copy and paste your PSMILES string below. Ensure it contains exactly two `*` symbols.")
                # Pre-fill text area if an example was selected, otherwise use its current state
                manual_default = st.session_state.get('example_psmiles_for_input', '')
                if 'manual_psmiles_text_area' in st.session_state and st.session_state.manual_psmiles_text_area and not manual_default:
                    manual_default = st.session_state.manual_psmiles_text_area # Preserve user's manual input if no new example

                psmiles_input_value = st.text_area(
                    "Enter PSMILES:",
                    value=manual_default,
                    height=100,
                    key="manual_psmiles_text_area",
                    # submit_on_change=True # <--- Add this parameter here
                )
        
        # --- Real-time validation and visualization ---
        # Only process if the input PSMILES has actually changed since the last run
        if psmiles_input_value and psmiles_input_value != st.session_state.input_psmiles_value_current_run:
            st.session_state.input_psmiles_value_current_run = psmiles_input_value # Update tracker

            canonical_ps_obj, canonical_mol, validation_error = validate_psmiles(psmiles_input_value)
            if validation_error:
                st.session_state.realtime_canonical_mol_display = None
                st.session_state.realtime_canonical_psmiles_str = ""
                st.error(f"Real-time Validation Error: {validation_error}")
            else:
                st.session_state.realtime_canonical_mol_display = canonical_mol
                st.session_state.realtime_canonical_psmiles_str = str(canonical_ps_obj)


        elif not psmiles_input_value: # Clear display if input becomes empty
            st.session_state.realtime_canonical_mol_display = None
            
            st.session_state.realtime_canonical_psmiles_str = ""
            

        # Structural Visualizations moved to col_viz, next to Ketcher UI
        with col_viz:
            st.subheader(" Step 2: Structural Visualizations")
            
            # Display Canonicalized Polymer Structure (real-time)
            st.markdown("#### Canonicalized Polymer Structure")
            if st.session_state.realtime_canonical_mol_display:
                # --- CHANGE START ---
                svg_output_canonical = mol_to_svg(st.session_state.realtime_canonical_mol_display, width=300, height=300)
                if svg_output_canonical: # Check if a valid SVG string was returned
                    st.image(svg_output_canonical, width=300) # Pass SVG string directly, use width for scaling
                else:
                    st.warning("Could not render Canonical Polymer Structure (drawing failed).")
                # --- CHANGE END ---
                # st.image(mol_to_svg(st.session_state.realtime_canonical_mol_display, width=300, height=300), width=300) # Explicit size
                st.markdown(f"**Canonicalised PSMILES:** `{st.session_state.realtime_canonical_psmiles_str}`")
            elif st.session_state.input_psmiles_value_current_run: # If input exists but validation failed
                st.warning("Please Input the Polymer Psmile or Draw from ketcher tool to genrate Canonicalised Structre (check PSMILES validity).")
            else:
                st.info("Draw or enter PSMILES for real-time visualization.")
        
        
        st.markdown(f"**Current PSMILES Input:** `{psmiles_input_value}`" if psmiles_input_value else "**Waiting for PSMILES input...**")

        st.markdown("---")
        st.header(" Step 3: Compute Similarity and Toxicity Class Prediction")

        if st.button("Compute Similarity and Toxicity Class Prediction"):
            # Reset analysis_data to ensure fresh start, not to affect real-time display variables
            st.session_state.analysis_data = {} 
            st.session_state.similarity_results = [] # Initialize as empty list
            
            # Use psmiles_input_value (current value) for analysis
            if psmiles_input_value: # Only proceed if there's an input
                with st.spinner("Processing Polymer for full analysis... This may take a moment."):
                    # Re-validate and process for full analysis (redundant but ensures fresh start)
                    canonical_ps_obj, canonical_mol_result, validation_error_result = validate_psmiles(psmiles_input_value)
                    if validation_error_result:
                        st.error(f"Analysis Validation Error: {validation_error_result}")
                        st.session_state.analysis_data['status'] = 'failed'
                        st.stop()

                    canonical_smiles_str_result = str(canonical_ps_obj)
                    st.session_state.analysis_data['input_psmiles'] = psmiles_input_value
                    st.session_state.analysis_data['canonical_psmiles'] = canonical_smiles_str_result

                

                    polymer_fp, poly_fp_error = generate_fingerprint([canonical_smiles_str_result], polybert_model)
                   

                    if poly_fp_error :
                        st.error(f"Fingerprint Generation Error for analysis: {poly_fp_error}")
                        st.session_state.analysis_data['status'] = 'failed'
                        st.stop()
                    
                    st.session_state.analysis_data['polymer_fp'] = polymer_fp[0]
                  

                    # Assign polymer FP to monomer_fp key for downstream UI compatibility
                    st.session_state.analysis_data['monomer_fp'] = st.session_state.analysis_data['polymer_fp'] 

                    input_atom_counts = get_atom_counts(psmiles_input_value)
                    input_atom_types = set(input_atom_counts.keys())

                    if not training_data_df.empty:
                        top_n_results, match_error = find_top_n_matches(
                            st.session_state.analysis_data['polymer_fp'], # Use polymer_fp directly
                            training_data_df,
                            input_atom_counts, # Pass atom counts for filtering/sorting
                            input_atom_types,  # Pass atom types for filtering/sorting
                            n=5
                        )
                        if match_error:
                            st.error(f"Similarity Matching Error: {match_error}")
                            st.session_state.analysis_data['status'] = 'failed'
                            st.stop()
                        st.session_state.similarity_results = top_n_results
                    else:
                        st.warning("Training data not loaded. Cannot perform similarity analysis.")
                        st.session_state.similarity_results = []

                    st.session_state.analysis_data['status'] = 'completed'
                    st.success("Analysis Complete! Please find below similarity analysis and toxicity class prediction.")
            else:
                st.warning("Please provide a PSMILES string to analyze.")

       
            # --- START OF MOVED SECTIONS FROM OLD TAB 2 (Similarity Analysis) ---
            st.markdown("---") # Separator before Similarity Analysis
            st.subheader("1.🔍 Similarity Analysis Results")
            # Check if similarity_results is not None and not empty
            if st.session_state.similarity_results and len(st.session_state.similarity_results) > 0:
                # --- FIX START: Define top_matches here ---
                top_matches = st.session_state.similarity_results
                         
                # The overall best match is the first element in the list
                best_match = top_matches[0]
                similarity_score = best_match['similarity_score']
                similarity_percentage = round(similarity_score * 100, 2)
                
                st.markdown(f"""
                    <div style='background-color:#f0f0f0; padding:15px; border-radius:5px; '> 
                        <h3 style='color:black;'>Overall Best Similarity Match</h3>
                        <p style='font-size:20px; color:black;'>Cosine Similarity Score: <strong>{similarity_score}</strong></p>
                        # <p style='font-size:20px; color:black;'>similarity Percentage: <strong>{similarity_percentage:.2f}%</strong></p>
                    </div>
                """, unsafe_allow_html=True)

                st.markdown("""
                - **Cosine Similarity**: We calculate the cosine similarity between the PolyBERT Generated fingerprint of the input polymer and those 
                  in our reference database of Tox21 Molecule Fingerprints. This metric measures how similar two molecular structures are in their vector space 
                  representation, with values ranging from 0 (completely different) to 1 (identical).
                """)

                if similarity_percentage < 90:
                    st.warning("⚠️ **Caution:** The similarity score for the best match is below 90%. Toxicity predictions may vary and should be interpreted with care.")
                else:
                    st.success("⚠️ **High Similarity Match:** Similarity score for the best match is 90% or above, indicating a strong structural match. howeevr, toxicity predictions may vary as per functional group.")
                
                st.markdown("---")

                st.subheader("2. Similarity Meter (Based on Best Match)")
                st.plotly_chart(create_similarity_meter(similarity_percentage), use_container_width=True)

                st.subheader("3. Best Matching Molecule from Tox21 Database")
                col_match_struct, col_match_details = st.columns(2)

                with col_match_struct:
                    st.markdown("#### Closely Fingerprint matching Tox21 Molecule Structure")
                    ref_mol = Chem.MolFromSmiles(best_match['smiles'])
                    if ref_mol:
                    # --- CHANGE START ---
                        svg_output_ref = mol_to_svg(ref_mol, width=350, height=350)
                        if svg_output_ref: # Check if a valid SVG string was returned
                            st.image(svg_output_ref, width=350) # Use explicit width here
                    else:
                        st.write("Could not render reference structure.")
                    # --- CHANGE END ---

                    # if ref_mol:
                    #     st.image(mol_to_svg(ref_mol), use_column_width=True)
                    # else:
                    #     st.write("Could not render reference structure.")

                with col_match_details:
                    st.markdown("#### Closely matching Tox21 Molecule Details")
                    st.write(f"**Tox Molecule SMILES:** `{best_match['smiles']}`")
                    st.write(f"**Predicted Toxicity Level :** `{best_match['loc'].upper()}`")
                    st.write(f"**Reference Chemical Abstract Service (CAS) Registry Number:** `{best_match.get('index', 'N/A')}`") # Assuming 'index' might exist

                
    
                
            
            # --- START OF MOVED SECTIONS FROM OLD TAB 3 (Toxicity Class Prediction) ---
            st.markdown("---") # Separator before Toxicity Prediction
            st.subheader("4. ☣️ Toxicity Class & Hazard Properties Prediction")
            # Check if similarity_results is not None and not empty
            if st.session_state.similarity_results and len(st.session_state.similarity_results) > 0:
                # Predict toxicity based on the absolute best match
                best_match_loc = st.session_state.similarity_results[0]['loc']
                toxicity_info = get_toxicity_level_info(best_match_loc)
                
                # Improved readability with dynamic text color based on background
                text_color = "black" if toxicity_info['color'] in ["#FFD700", "#5cb85c", "#e0f2f7"] else "white"
                st.markdown(f"""
                    <div style='background-color:{toxicity_info['color']}; padding:20px; border-radius:10px; color:{text_color};'>
                        <h2 style='text-align:center; color:{text_color};'>Predicted Toxicity Level: {toxicity_info['label']}</h2>
                        <p style='font-size:18px; text-align:center; color:{text_color};'>{toxicity_info['description']}</p>
                    </div>
                """, unsafe_allow_html=True)

                st.markdown("---")
                st.subheader("5. Predicted Hazard Properties")
                # st.markdown(
                #     """
                #     For more information, refer to the [REACH Regulation Article 57 (ANNEX XIV) Hazard Properties](https://reachonline.eu/reach/en/title-vii-chapter-1-article-57.html?kw=classification#anch--classification).
                #     """
                # )
                st.info("This section provides a preliminary indication. A full REACH assessment requires comprehensive data beyond similarity matching.")
                
                hazard_props = get_reach_hazard_properties(best_match_loc)
                col_h1, col_h2, col_h3 = st.columns(3)
                props_list = list(hazard_props.items())
                for i, (prop, status) in enumerate(props_list):
                    if i % 3 == 0:
                        with col_h1:
                            st.markdown(f"**{prop}:** {status}")
                    elif i % 3 == 1:
                        with col_h2:
                            st.markdown(f"**{prop}:** {status}")
                    else:
                        with col_h3:
                            st.markdown(f"**{prop}:** {status}")

            
                st.markdown("---")
                st.subheader("6. Fingerprint Comparison Visualization (Best Match vs. Query)")
                if st.session_state.analysis_data.get('polymer_fp') and best_match.get('fingerprints'): # Changed from monomer_fp to polymer_fp
                    st.plotly_chart(create_similarity_visualization(st.session_state.analysis_data['polymer_fp'], best_match['fingerprints'], query_label="Query Polymer FP (Used for Matching)"), use_container_width=True) # Changed label
                else:
                    st.info("Fingerprints not available for visualization.")
                
                st.markdown("---") # Keep the separator before the expander

            st.subheader("6.  Top 5 Structurally Similar Molecules from Tox21 Database")
            st.markdown("""
                        The following visualization shows the **Top 5 molecules** from the Tox21 dataset 
                        that are most structurally similar to the input polymer, based on **cosine similarity** 
                        of their molecular fingerprints. This helps in understanding the potential toxicity 
                        through reference molecules.
                        """)


            # --- START OF EXPANDER FOR TOP N MATCHES ---
            with st.expander(f"Top {len(top_matches)} Similar Compounds from Tox21 Database (Atom-Filtered & Sorted)", expanded=False):
                # The subheader is now inside the expander
                st.markdown("Explore the most similar molecules found after applying filters:")
                
                if st.session_state.similarity_results: # This check is technically redundant if the outer `if` passed, but harmless
                    for i, match in enumerate(top_matches): # Loop through top_matches
                        st.markdown(f"#### Match #{i+1} (Similarity: {match['similarity_score']:.4f})")
                        st.write(f"**Atom Match Score:** `{match['matching_atom_count']}`") # Display custom sort score
                        
                        match_col1, match_col2 = st.columns(2) # Define columns for each match item
                        with match_col1:
                            match_mol = Chem.MolFromSmiles(match['smiles'])
                            if match_mol:
                        # --- CHANGE START ---
                                svg_output_match = mol_to_svg(match_mol, width=250, height=250)
                                if svg_output_match: # Check if a valid SVG string was returned
                                    st.image(svg_output_match, width=250) # Use explicit width here
                                else:
                                    st.write("Could not render structure.")
                                # --- CHANGE END ---
                            else:
                                st.write("Could not render structure.")

                            # if match_mol:
                            #     st.image(mol_to_svg(match_mol, width=250, height=250), width=250) 
                            # else:
                            #     st.write("Could not render structure.")
                        with match_col2:
                            st.write(f"**SMILES:** `{match['smiles']}`")
                            st.write(f"**Toxicity Level:** `{match['loc'].upper()}`")
                            st.write(f"**CAS Number:** `{match.get('index', 'N/A')}`")
                        st.markdown("---") # Separator for each match
                else: # This 'else' block belongs to the 'if st.session_state.similarity_results:' inside the expander
                    st.info("No top matches found after atom-based filtering or analysis not yet performed.")   
            # --- END OF EXPANDER FOR TOP N MATCHES ---

            # --- Downloadable Report (Moved) ---
            st.markdown("---") # Separator before Download Report
            st.subheader("7. Full Analysis Report Download")
            if st.session_state.analysis_data and st.session_state.similarity_results and len(st.session_state.similarity_results) > 0:
                # Use the best match for the main report data
                best_match_for_report = st.session_state.similarity_results[0]
                Similarity_percentage_for_report = round(best_match_for_report['similarity_score'] * 100, 2)

                report_data = {
                    "Input_PSMILES": [st.session_state.analysis_data.get('input_psmiles', 'N/A')],
                    "Canonical_PSMILES": [st.session_state.analysis_data.get('canonical_psmiles', 'N/A')],
                    "Polymer_Fingerprint_600_Dims": [str(st.session_state.analysis_data.get('polymer_fp', [])).replace(', ', ';')], # Now explicitly polymer FP
                    "Cosine_Similarity_Score_Best_Match": [best_match_for_report.get('similarity_score', 'N/A')],
                    "Similarity_Percentage_Best_Match": [f"{similarity_percentage:.2f}%"],
                    "Predicted_Toxicity_Level_Best_Match": [toxicity_info['label'].split(' ')[0]],
                    "Best_Match_SMILES": [best_match_for_report.get('smiles', 'N/A')],
                    "Best_Match_Toxicity_LOC": [best_match_for_report.get('loc', 'N/A')],
                    "Best_Match_Fingerprint_600_Dims": [str(best_match_for_report.get('fingerprints', [])).replace(', ', ';')], # Store entire 600 dims as string
                    **{f"REACH_Hazard_{k.replace(' ', '_')}": [v] for k, v in hazard_props.items()},
                    "Safety_Recommendations": [toxicity_info['recommendations']]
                }
                
                for i, match in enumerate(st.session_state.similarity_results):
                    report_data[f"Top_{i+1}_SMILES"] = [match['smiles']]
                    report_data[f"Top_{i+1}_Similarity_Score"] = [match['similarity_score']]
                    report_data[f"Top_{i+1}_Toxicity_LOC"] = [match['loc']]
                    # Removed: You might also add top N fingerprints if needed, but it would make the CSV very wide
                    # report_data[f"Top_{i+1}_Fingerprint_600_Dims"] = [str(match['fingerprints']).replace(', ', ';')]

                report_df = pd.DataFrame(report_data)
                st.markdown(get_table_download_link(report_df, "PolyToxiQ_Analysis_Report.csv"), unsafe_allow_html=True)
            else:
                st.info("No analysis data or similarity results to generate a report.")
            # --- END OF MOVED SECTIONS FROM OLD TAB 3 ---


    # --- Start of New Tab 2 (Information & Resources) ---
    with tab_info_resources: # This is the new Tab 2
        st.header("📚 Information & Documentation")

        # Project background information (Moved from old Tab 1)
        with st.expander("📚 Project Background & Information", expanded=False):
            st.markdown("""
            ## About This Webapp
            
            This application predicts the toxicity level of polymers based on their PSMILES string representation using transfer learning techniques and Tox21 molecular fingerprinting.
            The web app deploys the best-performing model from our deep learning experiments the Frozen-Layer Fine-Tuned Deep Neural Network, which showed superior results on polymer hazard classification with a micro-average ROC-AUC of 0.92.
            
            ### Methodology
            The app uses the pre-trained fintuned Frozen Layred DNN Model  model to classify the polymer into one of three toxicity concern levels (High, Medium and Low) and predict the likelihood of **4 key hazard properties**:
            * **Carcinogenicity**, **Mutagenicity**, **Specific Target Organ Toxicity (STOT)**, **Aquatic Toxicity (AQUATOX)**
          
            #### Fingerprint Generation
            
            - **PolyBERT Embeddings**: We use the polyBERT sentence transformer to generate vector representations of polymer structures.
            - **Vector Similarity**: Cosine similarity measures how similar two molecular structures are in their vector space representation.
            - **Advanced Processing**: PSMILES strings undergo validity checking, canonicalization, and attachment point handling.
            """)

        # Add Polymer Structure Examples (descriptive, moved from old Tab 1)
        with st.expander("🧬 Polymer Structure Examples", expanded=False):
            st.markdown("""
            ### Polymer SMILES Notation
            
            In polymer SMILES (PSMILES), the `[*]` symbol represents connection points for repeating units in the polymer chain.
            Below are examples of common polymer structures and how they're represented in PSMILES notation.
            """)
            st.markdown("""
            For more information on PSMILES notation, see the [PSMILES documentation](https://psmiles.readthedocs.io/en/latest/).
            """)

        # Add about Ketcher information (moved from old Tab 1)
        with st.expander("🎨 About Ketcher", expanded=False):
            st.markdown("""
            ## Ketcher Chemical Structure Editor
            
            Ketcher is an open-source web-based chemical structure editor incorporating high performance, good portability, 
            light weight, and ability to easily integrate into a custom web-application. It is designed for chemists, 
            laboratory scientists and technicians who draw structures and reactions.
            
            ### Features
            - Drawing and editing chemical structures and reactions
            - Loading and saving structures in various formats (SMILES, Molfile, etc.)
            - Clean layout algorithm for structure visualization
            - Stereochemistry support
            
            ### Try Ketcher Online
            You can experiment with Ketcher's full capabilities at [Ketcher Official Demo](https://lifescience.opensource.epam.com/ketcher/).
            
            For more information, visit the [Ketcher GitHub Repository](https://github.com/epam/ketcher).
            """)

        # Moved from old Tab 3
        with st.expander("📚 Transfer learning (using Frozen layer Finetuning Learning)", expanded=False):
            st.markdown("""
            Our approach uses the transfer learning principles that allow us to make 
            predictions on novel polymer structures and their toxicity properties using 
            a **Deep Neural Network (DNN) pre-trained on the Tox21 molecular dataset**. 
            In this method, the early layers of the Tox 21 Molecule model are frozen to retain 
            fundamental  Tox21( Additive and plastcizsers) molecular feature extraction, while the later layers are fine‑tuned 
            using a small set of polymer data. This enables effective toxicity prediction 
            even when polymer-specific data is limited.
            """)
        
        # Moved from old Tab 3
        with st.expander("☣️ Toxicity Classification Levels", expanded=False):
            st.markdown("""
            Polymers are classified into three concern levels depending on their toxicity properties or Hazard Criteria (0 <= Hazard Criteria <= 8):
            - *carcinogenicity(CARCINOGEN)**, **mutagenic(MUTA)**, **specific target organ toxicity(STOT)**,  and **aquatic toxicity(AQUATOX)**
            
            Polymers are classified into three concern levels:
            
            - **High** ☣️☣️☣️☣️☣️: **(4 < Hazard Criteria <= 8)** These polymers may pose significant health or environmental risks and require strict handling protocols.
            
            - **Medium** ☣️☣️☣️: **(2 < Hazard Criteria <= 4)** Moderately concerning toxicity that requires proper handling and disposal procedures.
            
            - **Low** ☣️: **(0 <= Hazard Criteria < 2)** Minimal toxicity concern under normal usage conditions.
            """)
        
        # Moved from old Tab 3
        with st.expander("📚 References & Further Reading", expanded=False):
            st.markdown("""
            - [CompTOX21 Data Base and Challange](https://comptox.epa.gov/dashboard/chemical-lists/tox21sl)
            - [REACH -Registration, Evaluation, Authorisation and restriction of Chemicals) REGULATION Article 57 (ANNEX XIV) TOXICITY CRITERIA](https://reachonline.eu/reach/en/title-vii-chapter-1-article-57.html?kw=classification#anch--classification)
            - [Polymer Fingerprint and PSMILE](https://psmiles.readthedocs.io/en/latest/#what-is-a-psmiles-string)
            - [GitHUb Repository](https://github.com/Ramprasad-Group/psmiles)
            - [List of chemicals with high hazards for categorisation](https://www.industrialchemicals.gov.au/help-and-guides/list-chemicals-high-hazards-categorisation)
            - [Transfer Learning](https://pubs.acs.org/doi/10.1021/acs.jcim.0c00375)
            - [Scikit-learn Documentation](https://scikit-learn.org/stable/)
            - [SentenceTransformers Documentation](https://www.sbert.net/)
            - [SMILES Notation for Chemical Structures](https://en.wikipedia.org/wiki/Simplified_molecular-input_line-entry_system)
            """)
        
        # Moved from old Tab 3
        with st.expander("⚠️ Important Disclaimers", expanded=False): # Changed to expander
            st.warning("""
                **Disclaimer:** This tool provides toxicity predictions based on **structural similarity** to known compounds and **polyBERT embeddings**. 
                It is a **screening tool** and not a substitute for rigorous experimental testing or professional toxicological assessment.
                Predictions should be used for **informational purposes only** and not for regulatory decisions.
                The accuracy of predictions depends on the quality and representativeness of the training data.
            """)

# This ensures the main function runs when the script is executed
if __name__ == '__main__':
    main()
