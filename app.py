import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import base64
import plotly.express as px
import plotly.graph_objects as go
import altair as alt
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

# 1. Configure the Page
st.set_page_config(
    page_title="Luthfi's AI/ML Portfolio",
    page_icon="🚀",
    layout="wide"
)

# Initialize Session State to track the active page
if 'selected_page' not in st.session_state:
    st.session_state.selected_page = "About Me"

# Function to update the page when a button is clicked
def set_page(page_name):
    st.session_state.selected_page = page_name

# 2. Load the Model (Project 1)
# @st.cache_resource so it doesn't reload on every click of a button
@st.cache_resource
def load_model_file(filename):
    try:
        model = joblib.load(filename)
        return model
    except FileNotFoundError:
        st.error("Error: Model file not found. Please run 'python main.py' first.")
        return None

# ----------------------------------------------------
# SIDEBAR NAVIGATION
# ----------------------------------------------------
with st.sidebar:
    st.title(":rocket: Luthfi's AI/ML Portfolio")
    
    # 1. ABOUT ME BUTTON (Wide)
    if st.button("🙋‍♂️ About Me", use_container_width=True):
        set_page("About Me")

    # 2. MY PROJECTS DROPDOWN (Expander)
    # expanded=True means it stays open if we are currently looking at a project
    is_project_active = "Project" in st.session_state.selected_page
    
    with st.expander("📂 My Projects", expanded=is_project_active):
        
        # Project 1 Button
        if st.button("🏠 House Prices", use_container_width=True):
            set_page("Project 1")
            
        # Project 2 Button
        if st.button("✈️ Customer Segmentation", use_container_width=True):
            set_page("Project 2")
            
        # Project 3 Button
        if st.button("🗣️ Sentiment Analysis", use_container_width=True):
            set_page("Project 3")



# ==========================
# PAGE 1: ABOUT ME
# ==========================
if st.session_state.selected_page == "About Me":
    st.title("Hello! :wave:")
    
    col1, col2 = st.columns([3, 1], vertical_alignment="center") # Column 2 is 3x wider
    
    with col2:
        # Photo
        #st.image("./pict.jpg", use_container_width=True)
        # 1. Function to convert local image to Base64 (maintains high quality)
        def get_base64_img(path):
            with open(path, "rb") as f:
                data = f.read()
            return base64.b64encode(data).decode()

        # Load image
        img_path = "./pict.jpg"
        img_base64 = get_base64_img(img_path)

        # 2. Define the HTML and CSS for the circular image with a gradient border
        # We use a 'padding' trick on the outer div to create the border effect
        profile_html = f"""
            <div style="
                display: inline-block;
                padding: 4px; 
                background: linear-gradient(to right, #2af598, #009efd); 
                border-radius: 50%;
                line-height: 0;">
                <img src="data:image/jpeg;base64,{img_base64}" style="
                    width: 230px; 
                    height: 230px; 
                    border-radius: 50%; 
                    object-fit: cover;
                    border: 1px solid white; /* Optional white gap between image and gradient */
                    ">
            </div>
        """

        # 3. Display in Streamlit
        st.markdown(profile_html, unsafe_allow_html=True)
    
    with col1:
        # Custom CSS for the gradient effect
        luthfi_gradient = """
        <span style="
            background: linear-gradient(to right, #2af598, #009efd);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: bold;">
            Luthfi
        </span>
        """

        # Using the gradient inside the header
        st.markdown(
            f"<h2 style='text-align: left;'>I am Muhammad {luthfi_gradient} Fajrian 👨</h2>", 
            unsafe_allow_html=True
        )
        st.subheader("Data Annotator  | Aspiring AI/ML Engineer")
        st.write("""
        **From Ground Truth to Model Deployment.**
        
        As an Astronomy graduate from Institut Teknologi Bandung, I was trained to find patterns in the noise. 
        Currently, I work as an **Image and Machine Learning Annotator**, ensuring high-quality training data for AI applications. 
                 
        I realized that while _labeling_ data is crucial, I wanted to _build_ the models that learn from it.
        I am now bridging that gap through an intensive AI/ML Engineering Bootcamp by Dibimbing.id, mastering **End-to-End Machine Learning Pipelines** 
        to build systems that are not just accurate, but ***reliable.***
        """)
        
    st.divider()

    # 3-Column Layout for Skills
    st.subheader("Technical Expertise 💻")
    sk1, sk2, sk3 = st.columns(3)
    
    with sk1:
        st.markdown("**Core Skills**")
        st.write("- Programming (Python, SQL)")
        st.write("- Machine Learning (Scikit-Learn, Pandas, NumPy, Matplotlib, Seaborn)")
        st.write("- Deep Learning (YOLO, OpenCV, LangChain, TensorFlow, Keras)")
        st.write("- Data Annotation (Bounding Boxes, Image Captioning, Object Classification & Segmentation, Keypoint & Timestamp Annotation)")
        
    with sk2:
        st.markdown("**Tools & Platforms**")
        st.write("- VS Code & Jupyter Notebook")
        st.write("- PostgreSQL")
        st.write("- Streamlit & Docker")
        st.write("- CVAT, VGG Image Annotator, Label Studio, Roboflow")
        
    with sk3:
        st.markdown("**Soft Skills**")
        st.write("- Attention to Detail")
        st.write("- Analytical Thinking")
        st.write("- Quick Learning")
        st.write("- Problem-Solving")
        st.write("- English (Advanced)")

    st.divider()
    
    # Contact Links
    st.subheader("Connect with Me")
    st.write("🔗 [LinkedIn](https://www.linkedin.com/in/luthfifajrian)")
    st.write("🔗 [GitHub](https://github.com/luthfajr)")
    st.write("📧 luthfifajrian@gmail.com")

# ----------------------------------------------------
# PROJECT 1: HOUSE PRICES
# ----------------------------------------------------
elif st.session_state.selected_page == "Project 1":
    st.title("🏠 House Price Predictor")
    st.markdown("""
    A robust machine learning application designed to estimate residential property prices based on key features like overall quality, living area, and garage capacity, built using a modular MLOps architecture.
    - **Dataset:** [Kaggle House Prices Dataset](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)
    - **Model:** Random Forest
    - **Key Features:** Batch prediction, interactive analysis, real-time visualization
    - **Tech Stack:** Python, Scikit-Learn, Streamlit, Pandas
    """)
            
    # Create tabs
    tab1, tab2, tab3 = st.tabs(["📊 Data", "📈 Model Performance", "🎯 Prediction"])
    
    # --- TAB 1: VISUALIZATION ---
    with tab1:
        try:
            # Load the training data from disk for visualization
            df_viz = pd.read_csv("train.csv")
            
            st.subheader("House Prices Data Preview")
            
            st.write("First 10 rows of original data:")
            st.dataframe(df_viz.head(10))
            st.caption(f"Dataset dimension: 1,460 rows x 81 columns")

            st.divider()
            st.subheader("Distribution of Top 10 Features + Target")
            st.caption("To optimize performance, the model was trained exclusively on these top 10 features identified via feature importance analysis.")
            
            # 1. Prepare the columns to plot (10 Features + SalePrice)
            viz_features = [
                'OverallQual', 'GrLivArea', '2ndFlrSF', 
                'TotalBsmtSF', 'BsmtFinSF1', '1stFlrSF', 
                'LotArea', 'GarageCars', 'YearBuilt', 'TotRmsAbvGrd',
                'SalePrice'
            ]
            
            # 2. Create the Matplotlib Figure (4 Rows, 3 Columns)
            fig, axes = plt.subplots(4, 3, figsize=(18, 16))
            axes = axes.flatten() # Flattens the 4x3 grid into a list of 12 axes
            
            # 3. Loop through columns and plot
            for i, col in enumerate(viz_features):
                # Use Seaborn to plot Histogram + KDE
                sns.histplot(df_viz[col], kde=True, ax=axes[i], color='skyblue', edgecolor='black')
                axes[i].set_title(f"Distribution of {col}", fontsize=12, fontweight='bold')
                axes[i].set_xlabel(col)
                axes[i].set_ylabel("Count")
            
            # 4. Remove empty plots
            for i in range(len(viz_features), len(axes)):
                fig.delaxes(axes[i])
            
            # 5. Improve layout spacing
            plt.tight_layout()
            
            # 6. Render in Streamlit
            st.pyplot(fig)

            # Show stats summary below
            with st.expander("📊 View Statistical Summary"):
                st.dataframe(df_viz[viz_features].describe())
            
            st.divider()
            st.subheader("Top 10 Features + Target Correlation Matrix")

            # 1. Select numeric columns and calculate correlation
            numeric_cols = [
                'OverallQual', 'GrLivArea', '2ndFlrSF', 'TotalBsmtSF', 'BsmtFinSF1', 
                '1stFlrSF', 'LotArea', 'GarageCars', 'YearBuilt', 'TotRmsAbvGrd',
                'SalePrice'
            ]
            corr = df_viz[numeric_cols].corr()

            # 2. Create the Heatmap using Plotly
            fig = px.imshow(
                corr,
                text_auto='.2f',        # Shows the numbers rounded to 2 decimal places
                aspect="auto",          # Ensures cells are sized nicely
                color_continuous_scale='RdBu_r', # Red-Blue reversed
                labels=dict(color="Correlation"), # Legend label
                x=corr.columns,
                y=corr.index
            )

            # 3. Update layout for a cleaner look
            fig.update_layout(
                margin=dict(l=20, r=20, t=20, b=20),
                height=500
            )

            # 4. Display in Streamlit
            st.plotly_chart(fig, use_container_width=True)

            with st.expander("ℹ️ Feature Glossary & Definitions"):
                st.markdown("""
                | Feature | Full Name | Description |
                | :--- | :--- | :--- |
                | **OverallQual** | Overall Quality | Rates the overall material and finish of the house (1-10). |
                | **GrLivArea** | Above Grade Living Area | Total square feet of above-ground living area. |
                | **2ndFlrSF** | Second Floor Area | Total square footage of the second floor. |
                | **TotalBsmtSF** | Total Basement Area | Total square feet of the entire basement area. |
                | **BsmtFinSF1** | Finished Basement Area | Type 1 finished square feet in the basement. |
                | **1stFlrSF** | First Floor Area | Total square footage of the first floor. |
                | **LotArea** | Lot Size | Total lot size in square feet. |
                | **GarageCars** | Garage Capacity | Size of garage measured in car capacity. |
                | **YearBuilt** | Construction Year | The original year the house was built. |
                | **TotRmsAbvGrd**| Total Rooms Above Grade| Total rooms above ground level, excluding bathrooms. |
                | **SalePrice** | House Sale Price (Target Variable) | The sale price of the property in dollars. |
                """)
                
        except FileNotFoundError:
            st.error("Error: 'train.csv' not found in root folder.")

    # --- TAB 2: MODEL PERFORMANCE ---
    with tab2:
        st.subheader("Model Evaluation")
        
        try:
            # Load the test data we saved in main.py
            test_df = pd.read_csv("test_data.csv")
            y_actual = test_df['Actual_Price']

            features = [
                'OverallQual', 'GrLivArea', '2ndFlrSF', 'TotalBsmtSF', 'BsmtFinSF1', 
                '1stFlrSF', 'LotArea', 'GarageCars', 'YearBuilt', 'TotRmsAbvGrd'
            ]
            X_test = test_df[features]

            # INTERACTIVE MODEL SELECTOR
            model_option = st.selectbox(
                "Select Model to Evaluate:", 
                ["Random Forest", "Linear Regression (Baseline)"]
            )

            # SIMULATE PREDICTIONS based on choice
            if model_option == "Random Forest":
                model = load_model_file('model_rf.pkl')
            else:
                model = load_model_file('model_lr.pkl')
            
            # Calculate metrics
            if model:
                y_pred = model.predict(X_test)

                r2 = r2_score(y_actual, y_pred)
                mae = mean_absolute_error(y_actual, y_pred)
                mse = mean_squared_error(y_actual, y_pred)
                rmse = np.sqrt(mse)
                
                col1, col2, col3 = st.columns(3)
                col1.metric("R² Score (Accuracy)", f"{r2:.2%}") # formats as percentage
                col2.metric("Mean Absolute Error (MAE)", f"${mae:,.2f}")
                col3.metric("Root Mean Squared Error (RMSE)", f"${rmse:,.2f}")
 
            else:
                st.error(f"Model file for {model_option} not found. Run 'main.py'.")
                y_pred = np.zeros(len(y_actual)) # Dummy to prevent crash

        except Exception as e:
            st.error(f"Error loading data: {e}")
        
        st.divider()

        # Define a shared height for both charts
        CHART_HEIGHT = 400

        col1, col2 = st.columns(2, vertical_alignment="top")

        with col1:
            st.subheader("🔎 Actual vs Predicted Prices")
            
            fig1 = go.Figure()
            fig1.add_trace(go.Scatter(
                x=y_actual, 
                y=y_pred, 
                mode='markers',
                name='Predictions',
                marker=dict(color='#0072ff', opacity=0.5),
                hovertemplate="Actual: $%{x:,.0f}<br>Predicted: $%{y:,.0f}<extra></extra>"
            ))

            line_min, line_max = min(y_actual.min(), y_pred.min()), max(y_actual.max(), y_pred.max())
            fig1.add_trace(go.Scatter(
                x=[line_min, line_max], y=[line_min, line_max],
                mode='lines', name='Ideal Fit',
                line=dict(color='red', dash='dash', width=2)
            ))

            fig1.update_layout(
                height=CHART_HEIGHT, # Fixed height
                xaxis_title="Actual Price ($)",
                yaxis_title="Predicted Price ($)",
                margin=dict(l=10, r=10, t=20, b=10),
                legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
            )
            st.plotly_chart(fig1, use_container_width=True)

        with col2:
            st.subheader("📈 Learning Curve")
            lc_file = "lc_rf.csv" if model_option == "Random Forest" else "lc_lr.csv"
            
            try:
                lc_df = pd.read_csv(lc_file)
                lc_df.columns = ["Training_Size", "Training Error (MAE)", "Validation Error (MAE)"]
                
                # Using Plotly Express for the Learning Curve to match height perfectly
                fig2 = px.line(
                    lc_df, 
                    x='Training_Size', 
                    y=["Training Error (MAE)", "Validation Error (MAE)"],
                    labels={'value': 'MAE', 'Training_Size': 'Training Size'},
                    color_discrete_sequence=['#5da5da', '#0072ff']
                )

                fig2.update_layout(
                    height=CHART_HEIGHT, # Matches col1 exactly
                    margin=dict(l=10, r=10, t=20, b=10),
                    legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
                    xaxis_title="Training Size",
                    yaxis_title="Error (MAE)",
                    legend_title_text=''
                )
                st.plotly_chart(fig2, use_container_width=True)
                    
            except FileNotFoundError:
                st.warning(f"File '{lc_file}' not found.")

        st.divider()

    # --- TAB 3: PREDICTION ---
    with tab3:
        st.header("Batch Prediction")
        st.info("Upload a CSV file containing house details to generate price predictions.")

        def reset_state():
            if 'prediction_done' in st.session_state:
                st.session_state['prediction_done'] = False
            if 'prediction_result' in st.session_state:
                del st.session_state['prediction_result']

        # ---------------------------------------------------------
        # STEP 1: CHOOSE MODEL
        # ---------------------------------------------------------
        st.subheader("1. Select Model")
        st.write("Which model should perform the prediction?")
        model_choice_pred = st.radio(
            "Which model should perform the prediction?",
            ["Random Forest", "Linear Regression (Baseline)"],
            horizontal=True,
            key="pred_model_choice",
            label_visibility="collapsed",
            on_change=reset_state
        )
    
        # ---------------------------------------------------------
        # STEP 2: DOWNLOAD TEMPLATE
        # ---------------------------------------------------------
        st.subheader("2. Download Template")
        st.markdown("Download the template to ensure the format is correct. Your CSV must contain these exact **10 columns**.")
        
        # Create a sample dictionary with the 10 Features
        sample_data = {
            'OverallQual': [7, 5, 8],          # Quality 1-10
            'GrLivArea': [1710, 1262, 2300],   # Sq Ft
            '2ndFlrSF': [728, 0, 900],         # Sq Ft
            'TotalBsmtSF': [856, 1262, 1500],  # Sq Ft
            'BsmtFinSF1': [706, 978, 1000],    # Sq Ft
            '1stFlrSF': [856, 1262, 1400],     # Sq Ft
            'LotArea': [8450, 9600, 11250],    # Sq Ft
            'GarageCars': [2, 2, 3],           # Count
            'YearBuilt': [2003, 1976, 2010],   # Year
            'TotRmsAbvGrd': [8, 6, 9]          # Count
        }
        df_sample = pd.DataFrame(sample_data)
        csv_sample = df_sample.to_csv(index=False).encode('utf-8')
        
        st.download_button(
            label="📥 Download CSV Template",
            data=csv_sample,
            file_name="house_prediction_template.csv",
            mime="text/csv"
        )
        
        st.divider()

        # ---------------------------------------------------------
        # STEP 3: UPLOAD AND PREDICT
        # ---------------------------------------------------------
        st.subheader("3. Upload & Run")

        uploaded_file = st.file_uploader(
            "Upload your completed CSV here:",
            type=["csv"],
            on_change=reset_state)
        
        if uploaded_file is not None:
            try:
                # Read the file
                input_df = pd.read_csv(uploaded_file)
                st.write("### Data Preview:")
                st.dataframe(input_df.head())
                
                # Define the EXACT features required (The Top 10)
                required_features = [
                    'OverallQual', 'GrLivArea', '2ndFlrSF', 'TotalBsmtSF', 'BsmtFinSF1', 
                    '1stFlrSF', 'LotArea', 'GarageCars', 'YearBuilt', 'TotRmsAbvGrd'
                ]
                
                # VALIDATION: Check if all columns exist
                missing_cols = [col for col in required_features if col not in input_df.columns]
                
                if not missing_cols:
                    if st.button("🚀 Run Prediction Pipeline"):
                        
                        # 1. Select Model File
                        if model_choice_pred == "Random Forest":
                            model = load_model_file("model_rf.pkl")
                        else:
                            model = load_model_file("model_lr.pkl")
                        
                        if model:
                            # 2. Filter & Order Columns (Crucial for Scikit-Learn)
                            # We only take the 10 columns model knows about, in the right order
                            X_input = input_df[required_features]
                            
                            # 3. Predict
                            predictions = model.predict(X_input)
                            
                            # 4. Append Result
                            input_df['PredictedPrice'] = predictions
                            
                            # --- SAVE TO SESSION STATE ---
                            # We save the data so it doesn't disappear when downloading
                            st.session_state['prediction_result'] = input_df
                            st.session_state['prediction_done'] = True
                            
                        else:
                            st.error(f"Error: Model file not found. Please run 'main.py' to train {model_choice_pred}.")

                    # 4. Display Results (Persistent Block)
                    # We check if 'prediction_done' is True in memory. 
                    # This stays True even after clicking Download.
                    if st.session_state.get('prediction_done'):
                        st.success(f"Success! Generated {len(st.session_state['prediction_result'])} predictions using {model_choice_pred}.")
                        
                        st.subheader("Results:")
                        
                        # Get the data from memory
                        result_df = st.session_state['prediction_result']
                        
                        # Formatting
                        st.dataframe(
                            result_df.head().style.format({"PredictedPrice": "${:,.2f}"})
                        )
                        
                        # 5. Download Button
                        csv_result = result_df.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="💾 Download Results with Predictions",
                            data=csv_result,
                            file_name="house_price_predictions.csv",
                            mime="text/csv"
                        )
      
                else:
                    st.error(f"❌ Validation Error: Your CSV is missing these columns: {missing_cols}")
                    st.warning("Please download the template above to get the correct format.")
                        
            except Exception as e:
                st.error(f"An error occurred: {e}")

# ----------------------------------------------------
# PROJECT 2: CUSTOMER SEGMENTATION
# ----------------------------------------------------
elif st.session_state.selected_page == "Project 2":
    st.title("✈️ Airline Customer Segmentation")
    st.write("""
    An unsupervised machine learning project that implements the **LRFMC Model**
    (Length, Recency, Frequency, Monetary, Discount) to analyze passenger value and behavior. This segmentation helps airlines identify VIP customers and tailor retention strategies.

    - **Dataset:** [Air China Customer Segmentation Dataset](https://github.com/luthfajr/my-ml-portfolio/blob/main/other_projects_data/project_2_segmentation/flight.csv)
    - **Model:** K-Means Clustering
    - **Key Features:** LRFMC Feature Engineering, Elbow Method optimization, and customer profiling based on loyalty tiers
    - **Tech Stack:** Python, Pandas, Scikit-Learn, Matplotlib/Seaborn
    """)
    
    tab1, tab2 = st.tabs(["📊 Data", "🔎 Modeling Results & Interpretations"])
    
    with tab1:
        # Load the training data from disk for visualization
        df_air = pd.read_csv("./other_projects_data/project_2_segmentation/flight.csv")
        # Load the specific LRFMC data
        df_lrfmc = pd.read_csv("./other_projects_data/project_2_segmentation/df_lrfmc_processed.csv")
        
        st.subheader("Airline Customer Data Preview")
        
        st.write("First 5 rows of original data:")
        st.dataframe(df_air.head())
        st.caption(f"Dataset dimension: 62,988 rows x 23 columns")

        st.write("First 5 rows of processed LRFMC features:")
        st.dataframe(df_lrfmc.head())
        st.caption(f"Dataset dimension: 61,216 rows x 5 columns")

        with st.expander("ℹ️ LRFMC Model Glossary & Definitions"):
                st.write("This project utilizes the **LRFMC Model** ([Tao Y., 2020](https://books.google.co.id/books?id=CcH4DwAAQBAJ&pg=PA95&lpg=PA95&dq=chinese+member+airline+data+customer+bp_sum&source=bl&ots=MuNwvzNnN-&sig=ACfU3U0hPyubVpBG7RGuxmQgm9Zn7m2g6g&hl=en&sa=X&ved=2ahUKEwjZsKzHy7LsAhWZaCsKHW9XDW8Q6AEwCHoECAoQAg#v=onepage&q=chinese%20member%20airline%20data%20customer%20bp_sum&f=false)) "
                "for customer segmentation. The features are derived from `FFP_DATE`, `LOAD_TIME`, `FLIGHT_COUNT`, `avg_discount`, `SEG_KM_SUM`, and `LAST_TO_END`.")
                
                st.markdown("""
                | Metric | Derived From | Full Name | Description |
                | :--- | :--- | :--- | :--- |
                | **L** | `LOAD_TIME` - `FFP_DATE` | **Relationship Length** | The duration of the customer's membership (in months), calculated from the join date to the observation date. |
                | **R** | `LAST_TO_END` | **Recency** | The interval (in months) since the customer's last flight up to the observation date. |
                | **F** | `FLIGHT_COUNT` | **Frequency** | The total number of flights taken by the customer during the observation period. |
                | **M** | `SEG_KM_SUM` | **Mileage (Monetary)** | The total flight distance (in km) accumulated by the customer during the observation period. |
                | **C** | `avg_discount` | **Discount Coefficient** | The average discount factor utilized by the customer during the observation period. |
                """)

        st.divider()

        st.subheader("LRFMC Feature Distributions")

        try:
            # 2. Setup the Grid (2 Rows, 3 Columns)
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            axes = axes.flatten() # Flattens the 2x3 grid into a list of 6 slots
            
            # 3. Loop through the 5 columns
            for i, col in enumerate(df_lrfmc.columns):
                sns.histplot(df_lrfmc[col], kde=True, ax=axes[i], color='teal', edgecolor='black')
                axes[i].set_title(f"Distribution of {col}", fontsize=10, fontweight='bold')
                axes[i].set_xlabel(col)
                axes[i].set_ylabel("Count")
                
            # 4. Remove the 6th empty slot 
            if len(df_lrfmc.columns) < len(axes):
                fig.delaxes(axes[5])
                
            # 5. Clean Layout
            plt.tight_layout()
            
            # 6. Show in Streamlit
            st.pyplot(fig)

            # Show stats summary below
            with st.expander("📊 View Statistical Summary"):
                st.dataframe(df_lrfmc.describe())

        except FileNotFoundError:
            st.error("File 'lrfmc.csv' not found in 'other_projects_data/project_2_segmentation/'.")

    with tab2:
        st.subheader("Modeling Results & Interpretations")
        
        st.info("""
        **Methodology:** The optimal number of clusters (**K=5**) was determined using the **Elbow Method** (analyzing Inertia & Distortion) 
        and validated via **Silhouette Score Analysis** to ensure distinct and cohesive groups.
        """)
        
        st.divider()

        # 2. Row 1: Scatter Plot & Distribution (Side by Side)
        col1, col2 = st.columns([1.165, 1])
        
        with col1:
            st.subheader("Cluster Visualization (PCA)")
            st.image("./other_projects_data/project_2_segmentation/clustering_result.png", caption="2D Visualization of 5 Distinct Clusters")
            st.write("PCA reduction shows clear separation between the identified segments.")

        with col2:
            st.subheader("Customer Distribution")
            st.image("./other_projects_data/project_2_segmentation/customer_per_cluster.png", caption="Percentage of Customers per Cluster")
            st.write("The customer base is fairly distributed, with Cluster 4 being the largest segment (~23%).")

        st.divider()
        st.subheader("Cluster Profiling (LRFMC)")
        # 3. Row 2: Radar Chart
        col1, col2 = st.columns(2)

        with col1:
            
            st.image("./other_projects_data/project_2_segmentation/radar_chart.png", use_container_width=True)
            
            st.caption("Radar Chart showing the dominant characteristics (Centroids) of each cluster.")

        with col2:
            # 4. Interpretation
            with st.expander("💡 Interpretation of Clusters", expanded=True):
                st.markdown("""
                Based on the LRFMC metrics shown in the charts above, we can categorize the 5 clusters as follows:
                
                *   **Cluster 1 (Low-Value Infrequent Flyers):** 
                    *   **Characteristics:** Moderate frequency and mileage, but short membership history and low recency.
                    *   **Insight:** They contribute the least value compared to other groups.
                
                *   **Cluster 2 (New & Low-Engagement):** 
                    *   **Characteristics:** **High Recency** (flew recently), but very low on all other metrics (Mileage, Frequency, Duration).
                    *   **Insight:** Likely new customers who just took their first flight.
                
                *   **Cluster 3 (High-Value Frequent Flyers):** 
                    *   **Characteristics:** **High Frequency (F) & Mileage (M)**.
                    *   **Insight:** These are the top revenue generators, though they haven't flown recently (Low R), posing a potential churn risk.
                
                *   **Cluster 4 (Established Loyal Members):** 
                    *   **Characteristics:** **Highest Membership Length (L)**.
                    *   **Insight:** Long-term members with consistent, average behavior across other metrics. The "Steady" base.
                
                *   **Cluster 5 (Discount-Seeking Recent Flyers):** 
                    *   **Characteristics:** **Highest Discount (C)** and High Recency (R).
                    *   **Insight:** Price-sensitive customers who flew recently, likely triggered by a promotion, but on short-distance flights.
                """)
        
        st.divider()

        st.header("Cluster Profiling & Recommendations")
    
        # 1. THE SUMMARY TABLE
        st.subheader("LRFMC Value Composition per Cluster")
        
        summary_data = {
            "Cluster": ["Cluster 1", "Cluster 2", "Cluster 3", "Cluster 4", "Cluster 5"],
            "High Value": ["", "R", "F, M", "L", "C, R"],
            "Average Value": ["F, M, C", "", "L, C", "R, F, M, C", "L"],
            "Low Value": ["L, R", "L, F, M, C", "R", "", "F, M"]
        }
        df_summary = pd.DataFrame(summary_data)
        
        st.table(df_summary)
        
        # 2. INTERPRETATION & RECOMMENDATION TABS
        tab_inter, tab_rec = st.tabs(["💡 Detailed Interpretations", "📢 Business Recommendations"])
        
        # --- TAB A: INTERPRETATIONS ---
        with tab_inter:
            st.write("Below is the detailed behavioral analysis of each customer segment.")
            
            with st.expander("🟣 Cluster 1: Low-Value Infrequent Flyers (21.54%)"):
                st.write("""
                **Characteristics:**
                *   **Medium:** Frequency (F), Mileage (M), Discount (C).
                *   **Low:** Membership Length (L), Recency (R).
                
                **Analysis:** 
                These customers joined recently, but it has been a long time since their last flight. Compared to other groups, they contribute the **least profit** to the airline.
                """)

            with st.expander("🔵 Cluster 2: New & Low-Engagement Customers (19.60%)"):
                st.write("""
                **Characteristics:**
                *   **High:** Recency (R) - *Meaning they flew very recently.*
                *   **Low:** Length (L), Frequency (F), Mileage (M), Discount (C).
                
                **Analysis:** 
                These are likely **new customers** who just took their first few flights. However, their engagement is low across all other metrics: they don't fly often, haven't earned many discounts, and haven't been members for long.
                """)

            with st.expander("🟢 Cluster 3: High-Value Frequent Flyers (21.13%)"):
                st.write("""
                **Characteristics:**
                *   **High:** Frequency (F), Mileage (M).
                *   **Medium:** Length (L), Discount (C).
                *   **Low:** Recency (R) - *Meaning they haven't flown in a while.*
                
                **Analysis:** 
                These customers fly often and cover long distances. They have been members for a moderate time and receive average discounts. **Crucially**, they haven't flown recently (Churn risk). Despite this, they are the **Highest Value** customers based on revenue contribution.
                """)

            with st.expander("🌿 Cluster 4: Established Loyal Members (23.84%)"):
                st.write("""
                **Characteristics:**
                *   **High:** Membership Length (L).
                *   **Medium:** Recency (R), Frequency (F), Mileage (M), Discount (C).
                
                **Analysis:** 
                These are the most loyal members in terms of duration. They have been with the airline the longest. All other activity metrics (flights, distance, usage) are consistent and average. They are the "Steady" customer base.
                """)

            with st.expander("🟡 Cluster 5: Discount-Seeking Recent Flyers (13.88%)"):
                st.write("""
                **Characteristics:**
                *   **High:** Discount (C), Recency (R).
                *   **Medium:** Membership Length (L).
                *   **Low:** Frequency (F), Mileage (M).
                
                **Analysis:** 
                This group hunts for **Discounts**. They flew recently (likely using a promo), but generally fly rarely and for short distances. They have been members for a while but are price-sensitive.
                """)

        # --- TAB B: RECOMMENDATIONS ---
        with tab_rec:
            st.write("Strategic actions to maximize value from each segment.")
            
            st.info("Strategy: Retain High Value, Develop New Users, & Re-engage Low Value.")

            with st.expander("Strategy for Cluster 1 (Low-Value Infrequent)"):
                st.markdown("""
                *   **Re-engagement Campaigns:** Send "We miss you!" emails with limited-time offers or bonus points for a comeback flight.
                *   **Cost-Efficient Marketing:** Focus on low-cost channels (Email/App push). Avoid heavy discounts as the Return on Investment (ROI) for this group is low.
                """)

            with st.expander("Strategy for Cluster 2 (New & Low-Engagement)"):
                st.markdown("""
                *   **Onboarding:** Send "Welcome" emails explaining the membership benefits, how to earn points, and loyalty tiers.
                *   **Bundle Offers:** Promote popular short-haul routes with attractive bundles (e.g., flight + hotel discount).
                *   **Follow-up:** If inactive for 2-3 months, send a reminder email highlighting the perks they are missing.
                """)

            with st.expander("Strategy for Cluster 3 (High-Value Frequent) - 💎 VIP Focus"):
                st.markdown("""
                *   **VIP Handling:** Proactively manage their travel experience (priority check-in, fast support, immediate delay updates).
                *   **Personalization:** Offer deals based on their favorite routes and travel history.
                *   **Exclusive Rewards:** Free seat upgrades, anniversary points, or early access to promotions to prevent them from churning.
                """)

            with st.expander("Strategy for Cluster 4 (Established Loyal)"):
                st.markdown("""
                *   **Anniversary Rewards:** Celebrate their long membership with bonus points or promo codes.
                *   **Upselling:** Offer deals on long-haul vacation routes or incentives to upgrade their membership tier (e.g., to Platinum).
                *   **Gamification:** Show them how close they are to the next tier and what benefits await, motivating them to book that next flight.
                """)

            with st.expander("Strategy for Cluster 5 (Discount-Seekers)"):
                st.markdown("""
                *   **Flash Sales:** Utilize Email and App Push notifications for flash sales, especially during low-demand seasons.
                *   **Low-Effort Challenges:** "Fly 3 times in 3 months to get 3,000 extra points!" – keeps them active on short routes.
                *   **Cross-Selling:** Since they buy cheap tickets, try to sell add-ons like extra baggage, meals, or seat selection to increase profit margins.
                """)

# ==========================
# PROJECT 3 (SENTIMENT ANALYSIS)
# ==========================
elif st.session_state.selected_page == "Project 3":
    st.title("🗣️ Indonesian Sentiment Analysis (SMSA)")
    
    st.write("""
    A comparative deep learning study on the **IndoNLP SMSA** dataset. This project classifies Indonesian text into **Positive, Neutral, or Negative** sentiments.
    I experimented with three different text representation methods (**TF-IDF, GloVe, Word2Vec**) and performed hyperparameter tuning for each, resulting in 6 experimental trials.
    
    - **Dataset:** [IndoNLP SMSA](https://github.com/IndoNLP/indonlu/tree/master/dataset/smsa_doc-sentiment-prosa) (Document Sentiment Prosa)
    - **Classes:** Positive, Neutral, Negative
    - **Models Compared:** DNN with TF-IDF vs. GloVe vs. Word2Vec
    - **Tech Stack:** Python, TensorFlow/Keras, Scikit-Learn, Gensim
    """)

    tab1, tab2, tab3 = st.tabs(["📊 Data", "📈 Model Performance", "🎯 Prediction"])
    # --- TAB 1: DATA EXPLORATION ---
    with tab1:
        try:
            # Load sample data
            cols = ['text', 'label']
            df_smsa = pd.read_csv("./other_projects_data/project_3_sentiment/train_preprocess.tsv", sep="\t", names=cols, header=None)

            st.subheader("IndoNLP SMSA Data Preview")
            st.write("Samples of original data:")
            st.dataframe(df_smsa[['text', 'label']].sample(10))
            st.caption("Dataset dimension: 11,000 rows x 2 columns")
            
            st.divider()
            
            col1, col2 = st.columns([1.15, 1])
            
            with col1:
                st.subheader("Label Distribution")
                st.write("Distribution of sentiments in the dataset.")
                
                # 1. Prepare Data
                # Convert value_counts to a clean DataFrame for plotting
                chart_data = df_smsa['label'].value_counts().reset_index()
                chart_data.columns = ['Sentiment', 'Count'] # Rename for Axis Labels
                
                # 2. Create Interactive Chart (Altair)
                chart = alt.Chart(chart_data).mark_bar().encode(
                    x=alt.X('Sentiment', axis=alt.Axis(title='Sentiment Class')), # Custom X Label
                    y=alt.Y('Count', axis=alt.Axis(title='Total Count')),         # Custom Y Label
                    tooltip=['Sentiment', 'Count'], # Show info on hover
                    color=alt.Color(
                        'Sentiment', 
                        scale=alt.Scale(range=["#F25C38", '#2E86C1', "#19C09F"]), # Red, Blue, Teal
                        legend=None # Hide side legend since X-axis explains it
                    )
                ).properties(height=350) # Set chart height
                
                st.altair_chart(chart, use_container_width=True)
            
            with col2:
                st.subheader("Word Cloud")
                st.write("Most frequent words in the corpus.")
                try:
                    st.image("./other_projects_data/project_3_sentiment/wordcloud.png", use_container_width=True)
                except:
                    st.info("Word Cloud image (wordcloud.png) not found.")

        except FileNotFoundError:
            st.error("File 'smsa_sample.csv' not found. Please upload a sample to 'other_projects_data/project_3_sentiment/'.")
        except Exception as e:
            st.error(f"An error occurred loading data: {e}")

    # --- TAB 2: MODEL PERFORMANCE ---
    with tab2:
        st.subheader("Experimental Results (6 Trials)")
        st.write("Comparison of TF-IDF, GloVe, and Word2Vec embeddings (Base vs Tuned).")

        # -------------------------------------------------------
        # 1. SETUP DATA FOR ALL 6 TRIALS
        # -------------------------------------------------------
        # format: [Precision, Recall, F1-Score, Support]
        experiments = {
            "TF-IDF (Base)": {
                "prefix": "tfidf_base", 
                "acc": "79.8%",
                "data": [
                    ["Negative", 0.80, 0.88, 0.83, 204],
                    ["Neutral",  0.79, 0.47, 0.59, 88],
                    ["Positive", 0.80, 0.86, 0.83, 208]
                ]
            },
            "TF-IDF (Tuned)": {
                "prefix": "tfidf_tuned", 
                "acc": "77.8%",
                "data": [
                    ["Negative", 0.78, 0.87, 0.82, 204],
                    ["Neutral",  0.76, 0.50, 0.60, 88],
                    ["Positive", 0.78, 0.80, 0.79, 208]
                ]
            },
            "GloVe (Base)": {
                "prefix": "glove_base", 
                "acc": "62.2%",
                "data": [
                    ["Negative", 0.62, 0.74, 0.67, 204],
                    ["Neutral",  0.68, 0.22, 0.33, 88],
                    ["Positive", 0.62, 0.68, 0.65, 208]
                ]
            },
            "GloVe (Tuned)": {
                "prefix": "glove_tuned", 
                "acc": "68.0%",
                "data": [
                    ["Negative", 0.64, 0.87, 0.74, 204],
                    ["Neutral",  0.72, 0.47, 0.57, 88],
                    ["Positive", 0.74, 0.58, 0.65, 208]
                ]
            },
            "Word2Vec (Base)": {
                "prefix": "word2vec_base", 
                "acc": "61.2%",
                "data": [
                    ["Negative", 0.57, 0.94, 0.71, 204],
                    ["Neutral",  0.66, 0.33, 0.44, 88],
                    ["Positive", 0.71, 0.41, 0.52, 208]
                ]
            },
            "Word2Vec (Tuned)": {
                "prefix": "word2vec_tuned", 
                "acc": "59.8%",
                "data": [
                    ["Negative", 0.53, 0.98, 0.69, 204],
                    ["Neutral",  0.74, 0.19, 0.31, 88],
                    ["Positive", 0.80, 0.40, 0.53, 208]
                ]
            }
        }

        # -------------------------------------------------------
        # 2. INTERACTIVE SELECTOR
        # -------------------------------------------------------
        st.subheader("🔍 Detailed Experiment Drill-down")
        
        trial_choice = st.selectbox(
            "Select an Experiment to view details:",
            list(experiments.keys()) # Automatically gets names from dict above
        )

        # Get the specific data for the selected trial
        selected = experiments[trial_choice]
        prefix = selected["prefix"]

        # --- A. Dynamic Classification Report ---
        st.markdown(f"**1. Classification Report: {trial_choice}**")
        st.caption(f"Test Accuracy: **{selected['acc']}**")

        # Convert list to DataFrame
        df_report = pd.DataFrame(
            selected["data"], 
            columns=["Class", "Precision", "Recall", "F1-Score", "Support"]
        )
        
        # Display Table
        st.dataframe(
            df_report.style.format({
                "Precision": "{:.2f}", 
                "Recall": "{:.2f}", 
                "F1-Score": "{:.2f}",
                "Support": "{:.0f}"
            }),
            use_container_width=True,
            hide_index=True # Hides the 0,1,2 index numbers
        )

        # --- B. Images (Dynamic based on prefix) ---
        st.write("**2. Training Dynamics**")
        col_img1, col_img2 = st.columns(2)
        
        with col_img1:
            try:
                st.image(f"other_projects_data/project_3_sentiment/{prefix}_acc.png", caption="Accuracy vs Epoch", use_container_width=True)
            except:
                st.warning(f"Image {prefix}_acc.png not found.")

        with col_img2:
            try:
                st.image(f"other_projects_data/project_3_sentiment/{prefix}_loss.png", caption="Loss vs Epoch", use_container_width=True)
            except:
                st.warning(f"Image {prefix}_loss.png not found.")

        st.write("**3. Confusion Matrix**")
        try:
            c1, c2, c3 = st.columns([1, 2, 1])
            with c2:
                st.image(f"other_projects_data/project_3_sentiment/{prefix}_cm.png", caption=f"Confusion Matrix ({trial_choice})", use_container_width=True)
        except:
            st.warning(f"Image {prefix}_cm.png not found.")

        st.divider()

        # -------------------------------------------------------
        # 3. FINAL VERDICT
        # -------------------------------------------------------
        st.subheader("🏆 Final Verdict")
        
        # 1. Prepare the Data
        final_data = pd.DataFrame({
            "Model": ["TF-IDF Base", "TF-IDF Tuned", "GloVe Base", "GloVe Tuned", "Word2Vec Base", "Word2Vec Tuned"],
            "Test Accuracy": [0.798, 0.778, 0.622, 0.680, 0.612, 0.598]
        })

        # 2. Create the Chart
        sort_order = ["TF-IDF Base", "TF-IDF Tuned", "GloVe Base", "GloVe Tuned", "Word2Vec Base", "Word2Vec Tuned"]

        # Base chart definition
        base = alt.Chart(final_data).encode(
            x=alt.X('Model', sort=sort_order, axis=alt.Axis(labelAngle=0, title='Model Trials')),
            y=alt.Y('Test Accuracy', scale=alt.Scale(domain=[0, 1]), title='Test Accuracy Score'),
            tooltip=['Model', alt.Tooltip('Test Accuracy', format='.3f')]
        )

        # The Bars
        bars = base.mark_bar(color='#347093').encode()

        # The Text Labels (Numbers on top of bars)
        text = base.mark_text(
            align='center',
            baseline='bottom',
            dy=-5,  # Shift text up slightly
            color='white'  # Text color (will appear if outside bar, but let's stick to standard)
        ).encode(
            text=alt.Text('Test Accuracy', format='.3f'),
            color=alt.value('white') # If bar is dark, white text looks good inside, or use black above
        )
        
        # Make text readable (Black text above the bar)
        text_labels = base.mark_text(
            align='center',
            baseline='bottom',
            dy=-5
        ).encode(
            text=alt.Text('Test Accuracy', format='.3f')
        )

        # Combine Bars + Labels
        final_chart = (bars + text_labels).properties(
            title="Final Model Comparison",
            height=400
        )

        st.altair_chart(final_chart, use_container_width=True)

        # 3. Conclusion Text
        st.info("""
        **Conclusion:** 
        *   **TF-IDF Base** achieved the highest accuracy (**0.798**), proving that for this specific dataset size and vocabulary, simpler frequency-based vectors outperformed complex embeddings.
        *   Interestingly, **Tuning** slightly reduced accuracy for TF-IDF and Word2Vec, suggesting potential overfitting during the tuning process on the validation set.
        *   **GloVe Tuned** showed a significant improvement over its Base version (+5.8%), but still could not match the TF-IDF baseline.
        """)

    # --- TAB 3: LIVE PREDICTION ---
    with tab3:
        st.subheader("Live Sentiment Prediction")
        st.warning("🚧 **Under Development:** The live prediction module is currently being integrated and optimized for this web interface. Please check back later!")
        
        st.text_area("Enter text here:", disabled=True, placeholder="Model is currently offline...")
        st.button("Analyze", disabled=True)