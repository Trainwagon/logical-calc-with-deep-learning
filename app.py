import streamlit as st
import numpy as np
import os
from model import LogicalOperationModel


# Configure page
st.set_page_config(
    page_title="Logical Calculator - Deep Learning",
    page_icon="🧮",
    layout="wide"
)

# Initialize session state for models
if 'models_loaded' not in st.session_state:
    st.session_state.models_loaded = False
    st.session_state.models = {}


def load_or_train_models():
    operations = ['AND', 'OR', 'XOR']
    
    for op in operations:
        model = LogicalOperationModel(op)
        
        # Try to load existing model
        if not model.load_model():
            st.warning(f"Training {op} model (this may take a moment)...")
            model.create_model()
            model.train(epochs=2000, verbose=0)
            model.save_model()
            st.success(f"{op} model trained successfully!")
        
        st.session_state.models[op] = model
    
    st.session_state.models_loaded = True


def main():
    # Title and description
    st.title("🧮 Logical Calculator with Deep Learning")
    st.markdown("""
    This application uses **neural networks** to perform logical operations!
    The models are trained to learn AND, OR, and XOR operations from scratch.
    """)
    
    # Load models
    if not st.session_state.models_loaded:
        with st.spinner("Loading models..."):
            load_or_train_models()
    
    st.success("All models loaded and ready!")
    
    # Create tabs for different sections
    tab1, tab2 = st.tabs(["🔢 Calculator", "📊 Truth Tables"])
    
    with tab1:
        st.header("Logical Operations Calculator")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Input Values")
            input1 = st.selectbox("Input 1:", [0, 1], key="input1")
            input2 = st.selectbox("Input 2:", [0, 1], key="input2")
            
            st.info(f"**Inputs:** {input1} and {input2}")
        
        with col2:
            st.subheader("Select Operation")
            operation = st.radio(
                "Choose logical operation:",
                ["AND", "OR", "XOR"],
                horizontal=True
            )
        
        st.markdown("---")
        
        # Perform calculation
        if st.button("🚀 Calculate", type="primary", use_container_width=True):
            model = st.session_state.models[operation]
            prediction, probability = model.predict(input1, input2)
            
            st.markdown("### Results")
            
            result_col1, result_col2, result_col3 = st.columns(3)
            
            with result_col1:
                st.metric("Operation", operation)
            
            with result_col2:
                st.metric("Result", f"{prediction}")
            
            with result_col3:
                confidence = probability if prediction == 1 else (1 - probability)
                st.metric("Confidence", f"{confidence*100:.2f}%")
            
            # Visual representation
            st.markdown("### Visual Representation")
            st.code(f"{input1} {operation} {input2} = {prediction}")
            
            # Show probability details
            with st.expander("🔍 See Model Details"):
                st.write(f"**Raw Model Output (Probability):** {probability:.6f}")
                st.write(f"**Threshold:** 0.5")
                st.write(f"**Decision:** {'1 (True)' if prediction == 1 else '0 (False)'}")
                
                # Show model accuracy
                loss, accuracy = model.evaluate()
                st.write(f"**Model Accuracy:** {accuracy*100:.2f}%")
                st.write(f"**Model Loss:** {loss:.6f}")
    
    with tab2:
        st.header("Truth Tables")
        st.markdown("Complete truth tables for all logical operations:")
        
        col1, col2, col3 = st.columns(3)
        
        for idx, op in enumerate(['AND', 'OR', 'XOR']):
            model = st.session_state.models[op]
            
            with [col1, col2, col3][idx]:
                st.subheader(f"{op} Operation")
                
                # Create truth table
                truth_table = []
                for i in [0, 1]:
                    for j in [0, 1]:
                        pred, prob = model.predict(i, j)
                        truth_table.append({
                            'A': i,
                            'B': j,
                            'Result': pred,
                            'Confidence': f"{(prob if pred == 1 else (1-prob))*100:.1f}%"
                        })
                
                st.table(truth_table)
                
                # Show accuracy
                loss, accuracy = model.evaluate()
                st.success(f"Accuracy: {accuracy*100:.2f}%")

if __name__ == "__main__":
    main()
