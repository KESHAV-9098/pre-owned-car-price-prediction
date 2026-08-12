# ============================================================
# CARPRICE AI
# Indian Pre-Owned Car Price Prediction
# ============================================================

import streamlit as st
import pandas as pd
import joblib


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="CarPrice AI",
    page_icon="🚗",
    layout="wide"
)


# ============================================================
# LOAD MODEL
# ============================================================

model = joblib.load(
    "models/car_price_model.pkl"
)


# ============================================================
# LOAD TRAINING DATASET
# ============================================================

train_df = pd.read_csv(
    "dataset/Cap_Training_Data_2025.csv"
)


# ============================================================
# LOAD MODEL PERFORMANCE
# ============================================================

model_metrics = pd.read_csv(
    "model_metrics.csv"
)

cv_results = pd.read_csv(
    "cv_results.csv"
)

# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("🚗 Pre-Owned Car Price Prediction")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Dashboard",
        "🎯 Predict Car Price",
        "🚘 Car Explorer",
        "📊 Model Analytics",
        "📈 Model Performance",
        "ℹ️ About Project"
    ]
)


# ============================================================
# DASHBOARD
# ============================================================

if page == "🏠 Dashboard":

    st.title("🚗 Pre-Owned Car Price Prediction")

    st.write(
        "AI-powered pre-owned car price prediction and "
        "fair market valuation system."
    )

    st.divider()


    # ========================================================
    # DASHBOARD METRICS
    # ========================================================

    total_cars = len(train_df)

    total_features = len(
        train_df.drop(columns=["Price"], errors="ignore").columns
    )

    best_model = model_metrics.loc[
        model_metrics["R2"].idxmax()
    ]

    mean_cv_r2 = cv_results["R2 Score"].mean()


    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            label="🚘 Training Cars",
            value=f"{total_cars:,}"
        )

    with col2:
        st.metric(
            label="📊 Features",
            value=total_features
        )

    with col3:
        st.metric(
            label="🎯 Model R²",
            value=f"{best_model['R2']:.2%}"
        )

    with col4:
        st.metric(
            label="🔄 CV R²",
            value=f"{mean_cv_r2:.2%}"
        )


    st.divider()


    # ========================================================
    # MODEL SNAPSHOT + DATASET SNAPSHOT
    # ========================================================

    col1, col2 = st.columns(2)


    # --------------------------------------------------------
    # MODEL SNAPSHOT
    # --------------------------------------------------------

    with col1:

        st.subheader("🤖 Model Snapshot")

        st.write(
            f"**Selected Model:** {best_model['Model']}"
        )

        st.write(
            f"**R² Score:** {best_model['R2']:.2%}"
        )

        st.write(
            f"**MAE:** ₹{best_model['MAE']:,.0f}"
        )

        st.write(
            f"**RMSE:** ₹{best_model['RMSE']:,.0f}"
        )

        st.success(
            "Model ready for price prediction"
        )


    # --------------------------------------------------------
    # DATASET SNAPSHOT
    # --------------------------------------------------------

    with col2:

        st.subheader("📋 Dataset Snapshot")

        st.write(
            f"**Total Cars:** {len(train_df):,}"
        )

        st.write(
            f"**Manufacturers:** "
            f"{train_df['Maker'].nunique():,}"
        )

        st.write(
            f"**Locations:** "
            f"{train_df['Location'].nunique():,}"
        )

        st.write(
            f"**Fuel Types:** "
            f"{train_df['fuel_type'].nunique():,}"
        )

        st.info(
            "Multiple vehicle attributes are used "
            "for price estimation."
        )


    st.divider()


    # ========================================================
    # PRICE INSIGHTS
    # ========================================================

    st.header("💰 Price Insights")

    col1, col2, col3 = st.columns(3)

    with col1:

        min_price = train_df.loc[
            train_df["Price"] >= 100000,
            "Price"
        ].min()

        st.metric(
            "Lowest Price",
            f"₹{min_price:,.0f}"
        )

    with col2:

        avg_price = train_df["Price"].mean()

        st.metric(
            "Average Price",
            f"₹{avg_price:,.0f}"
        )

    with col3:

        max_price = train_df["Price"].max()

        st.metric(
            "Highest Price",
            f"₹{max_price:,.0f}"
        )


    st.divider()


    # ========================================================
    # TOP MANUFACTURERS
    # ========================================================

    st.header("🚗 Popular Manufacturers")

    maker_counts = (
        train_df["Maker"]
        .value_counts()
        .head(10)
    )

    st.bar_chart(
        maker_counts
    )


    st.divider()


    # ========================================================
    # PROJECT HIGHLIGHTS
    # ========================================================

    st.header("✨ Project Highlights")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.subheader("🎯 Smart Prediction")

        st.write(
            "Predict the estimated market price of a "
            "pre-owned car using multiple vehicle attributes."
        )

    with col2:

        st.subheader("💰 Fair Valuation")

        st.write(
            "Provides a dynamic fair price range using "
            "a ±5% valuation band around the prediction."
        )

    with col3:

        st.subheader("📊 Model Analysis")

        st.write(
            "Explore model performance, cross-validation "
            "results and important dataset patterns."
        )


# ============================================================
# PREDICT CAR PRICE
# ============================================================

elif page == "🎯 Predict Car Price":

    st.title("🎯 Predict Car Price")

    st.write(
        "Select the vehicle details below to estimate its fair market value."
    )

    st.divider()

    # --------------------------------------------------------
    # BASIC VEHICLE SELECTION
    # --------------------------------------------------------

    st.header("🚘 Vehicle Information")

    col1, col2 = st.columns(2)

    with col1:

        maker = st.selectbox(
            "🚗 Car Maker",
            sorted(
                train_df["Maker"]
                .dropna()
                .unique()
            )
        )

    with col2:

        maker_models = sorted(
            train_df.loc[
                train_df["Maker"] == maker,
                "model"
            ]
            .dropna()
            .unique()
        )

        model_name = st.selectbox(
            "🚘 Car Model",
            maker_models
        )

        # --------------------------------------------------------
    # FILTER DATA FOR SELECTED CAR
    # --------------------------------------------------------

    model_data = train_df[
        (train_df["Maker"] == maker) &
        (train_df["model"] == model_name)
    ].copy()


    # --------------------------------------------------------
    # LOCATION
    # --------------------------------------------------------

    location_options = sorted(
        model_data["Location"]
        .dropna()
        .unique()
    )

    location = st.selectbox(
        "📍 Location",
        location_options
    )


    # --------------------------------------------------------
    # FUEL TYPE
    # --------------------------------------------------------

    fuel_options = sorted(
        model_data["fuel_type"]
        .dropna()
        .unique()
    )

    fuel_type = st.selectbox(
        "⛽ Fuel Type",
        fuel_options
    )


    # --------------------------------------------------------
    # TRANSMISSION
    # --------------------------------------------------------

    transmission_options = sorted(
        model_data["transmission"]
        .dropna()
        .unique()
    )

    transmission = st.selectbox(
        "⚙️ Transmission",
        transmission_options
    )

        # --------------------------------------------------------
    # VEHICLE SPECIFICATIONS
    # --------------------------------------------------------

    st.subheader("🔧 Vehicle Specifications")


    # --------------------------------------------------------
    # ENGINE POWER
    # --------------------------------------------------------

    engine_power_min = float(
        model_data["engine_power"].min()
    )

    engine_power_max = float(
        model_data["engine_power"].max()
    )

    engine_power_default = float(
        model_data["engine_power"].median()
    )

    engine_power = st.slider(
        "⚡ Engine Power",
        min_value=engine_power_min,
        max_value=engine_power_max,
        value=engine_power_default,
        step=1.0
    )


    # --------------------------------------------------------
    # DISTANCE DRIVEN
    # --------------------------------------------------------

    distance_min = int(
        model_data["Distance"].min()
    )

    distance_max = int(
        model_data["Distance"].max()
    )

    distance_default = int(
        model_data["Distance"].median()
    )

    distance = st.slider(
        "🛣️ Distance Driven",
        min_value=distance_min,
        max_value=distance_max,
        value=distance_default,
        step=1000
    )


    # --------------------------------------------------------
    # CAR AGE
    # --------------------------------------------------------

    age_min = int(
        model_data["Age of car"].min()
    )

    age_max = int(
        model_data["Age of car"].max()
    )

    age_default = int(
        model_data["Age of car"].median()
    )

    car_age = st.slider(
        "📅 Car Age (Years)",
        min_value=age_min,
        max_value=age_max,
        value=age_default,
        step=1
    )

    # --------------------------------------------------------
    # ENGINE DISPLACEMENT
    # --------------------------------------------------------

    engine_displacement_min = int(
        model_data["engine_displacement"].min()
    )

    engine_displacement_max = int(
        model_data["engine_displacement"].max()
    )

    engine_displacement_default = int(
        model_data["engine_displacement"].median()
    )

    engine_displacement = st.slider(
        "🔧 Engine Displacement (cc)",
        min_value=engine_displacement_min,
        max_value=engine_displacement_max,
        value=engine_displacement_default,
        step=100
    )


    # --------------------------------------------------------
    # DOOR COUNT
    # --------------------------------------------------------

    door_options = sorted(
        model_data["door_count"]
        .dropna()
        .unique()
    )

    door_count = st.selectbox(
        "🚪 Door Count",
        door_options
    )


    # --------------------------------------------------------
    # SEAT COUNT
    # --------------------------------------------------------

    seat_options = sorted(
        model_data["seat_count"]
        .dropna()
        .unique()
    )

    seat_count = st.selectbox(
        "💺 Seat Count",
        seat_options
    )


    # --------------------------------------------------------
    # OWNER TYPE
    # --------------------------------------------------------

    owner_options = sorted(
        model_data["Owner Type"]
        .dropna()
        .unique()
    )

    owner_type = st.selectbox(
        "👤 Owner Type",
        owner_options
    )


    # --------------------------------------------------------
    # VROOM AUDIT RATING
    # --------------------------------------------------------

    audit_rating_min = float(
        model_data["Vroom Audit Rating"].min()
    )

    audit_rating_max = float(
        model_data["Vroom Audit Rating"].max()
    )

    audit_rating_default = float(
        model_data["Vroom Audit Rating"].median()
    )

    vroom_audit_rating = st.slider(
        "⭐ Vroom Audit Rating",
        min_value=audit_rating_min,
        max_value=audit_rating_max,
        value=audit_rating_default,
        step=1.0
    )

        # --------------------------------------------------------
    # MANUFACTURE YEAR
    # --------------------------------------------------------

    manufacture_year = 2026 - car_age


    # --------------------------------------------------------
    # PREDICTION BUTTON
    # --------------------------------------------------------

    st.divider()

    predict_button = st.button(
        "💰 Estimate Car Price",
        use_container_width=True
    )


    # --------------------------------------------------------
    # MODEL PREDICTION
    # --------------------------------------------------------

    if predict_button:

        input_data = pd.DataFrame({
            "Maker": [maker],
            "model": [model_name],
            "Location": [location],
            "fuel_type": [fuel_type],
            "transmission": [transmission],
            "engine_power": [engine_power],
            "Distance": [distance],
            "Age of car": [car_age],
            "manufacture_year": [manufacture_year],
            "engine_displacement": [engine_displacement],
            "door_count": [door_count],
            "seat_count": [seat_count],
            "Owner Type": [owner_type],
            "Vroom Audit Rating": [vroom_audit_rating]
        })


        # ----------------------------------------------------
        # DISPLAY INPUT DATA FOR VERIFICATION
        # ----------------------------------------------------

        st.subheader("🔍 Selected Vehicle Details")

        st.dataframe(
            input_data,
            use_container_width=True
        )


        # ----------------------------------------------------
        # PREDICT PRICE
        # ----------------------------------------------------

        prediction = model.predict(
            input_data
        )[0]


        # ----------------------------------------------------
        # DYNAMIC FAIR PRICE BAND
        # ----------------------------------------------------

        lower_price = prediction * 0.95
        upper_price = prediction * 1.05


        # ----------------------------------------------------
        # DISPLAY RESULT
        # ----------------------------------------------------

        st.divider()

        st.header("💰 Estimated Fair Market Value")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.subheader("Lower Bound")
            st.write(
                f"### ₹{lower_price:,.0f}"
            )
            st.caption("-5%")

        with col2:
            st.subheader("Estimated Price")
            st.write(
                f"### ₹{prediction:,.0f}"
            )
            st.caption("Model Prediction")

        with col3:
            st.subheader("Upper Bound")
            st.write(
                f"### ₹{upper_price:,.0f}"
            )
            st.caption("+5%")

        st.success(
            f"Fair valuation range: "
            f"₹{lower_price:,.0f} – ₹{upper_price:,.0f}"
        )

    # --------------------------------------------------------
    # SELECTED VEHICLE SUMMARY
    # --------------------------------------------------------

    st.info(
        f"Selected vehicle: **{maker} {model_name}** | "
        f"{fuel_type} | {transmission} | {location}"
    )


# ============================================================
# CAR EXPLORER
# ============================================================

elif page == "🚘 Car Explorer":

    st.title("🚘 Car Explorer")

    st.write(
        "Explore cars from the dataset based on their market price."
    )

    st.divider()

    # --------------------------------------------------------
    # LOWEST PRICED CARS
    # --------------------------------------------------------

    st.header("💰 Lowest Priced Cars")

    lowest_cars = (
        train_df[train_df["Price"] >= 100000]
        .sort_values("Price")
        .head(5)
        .copy()
    )

    st.dataframe(
        lowest_cars,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # --------------------------------------------------------
    # HIGHEST PRICED CARS
    # --------------------------------------------------------

    st.header("💎 Highest Priced Cars")

    highest_cars = (
        train_df
        .sort_values("Price", ascending=False)
        .head(5)
        .copy()
    )

    st.dataframe(
        highest_cars,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# MODEL ANALYTICS
# ============================================================

elif page == "📊 Model Analytics":

    st.title("📊 Model Analytics")

    st.write(
        "Explore important patterns and relationships in the "
        "pre-owned car dataset."
    )

    st.divider()


    # --------------------------------------------------------
    # PRICE DISTRIBUTION
    # --------------------------------------------------------

    st.header("💰 Car Price Distribution")

    price_distribution = (
        train_df["Price"]
        .dropna()
        .value_counts()
        .sort_index()
        .rename_axis("Price")
        .reset_index(name="Number of Cars")
    )

    st.bar_chart(
        price_distribution,
        x="Price",
        y="Number of Cars"
    )


    st.divider()


    # --------------------------------------------------------
    # CARS BY MAKER
    # --------------------------------------------------------

    st.header("🚗 Cars by Manufacturer")

    maker_counts = (
        train_df["Maker"]
        .value_counts()
        .head(15)
    )

    st.bar_chart(
        maker_counts
    )


    st.divider()


    # --------------------------------------------------------
    # PRICE VS CAR AGE
    # --------------------------------------------------------

    st.header("📅 Price vs Car Age")

    age_price_data = (
        train_df[
            ["Age of car", "Price"]
        ]
        .dropna()
        .groupby("Age of car")["Price"]
        .mean()
        .sort_index()
    )

    st.line_chart(
        age_price_data
    )


    st.divider()


    # --------------------------------------------------------
    # PRICE VS DISTANCE
    # --------------------------------------------------------

    st.header("🛣️ Price vs Distance Driven")

    distance_price_data = (
        train_df[
            ["Distance", "Price"]
        ]
        .dropna()
        .groupby("Distance")["Price"]
        .mean()
        .sort_index()
    )

    st.line_chart(
        distance_price_data
    )


# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif page == "📈 Model Performance":

    st.title("📈 Model Performance")

    st.write(
        "Evaluation of the machine learning model used for "
        "pre-owned car price prediction."
    )

    st.divider()

    # --------------------------------------------------------
    # MODEL COMPARISON
    # --------------------------------------------------------

    st.header("🤖 Model Comparison")

    st.dataframe(
        model_metrics,
        use_container_width=True,
        hide_index=True
    )


    # --------------------------------------------------------
    # R² COMPARISON
    # --------------------------------------------------------

    st.subheader("📊 Model R² Comparison")

    r2_chart = model_metrics[
        ["Model", "R2"]
    ].set_index("Model")

    st.bar_chart(
        r2_chart
    )


    # --------------------------------------------------------
    # SELECTED MODEL METRICS
    # --------------------------------------------------------

    best_model = model_metrics.loc[
        model_metrics["R2"].idxmax()
    ]

    st.divider()

    st.header("🏆 Selected Model")

    st.success(
        f"{best_model['Model']} is the selected model "
        f"for the final prediction system."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("R² Score")
        st.write(
            f"### {best_model['R2']:.2%}"
        )

    with col2:
        st.subheader("MAE")
        st.write(
            f"### ₹{best_model['MAE']:,.0f}"
        )

    with col3:
        st.subheader("RMSE")
        st.write(
            f"### ₹{best_model['RMSE']:,.0f}"
        )


    # --------------------------------------------------------
    # CROSS-VALIDATION
    # --------------------------------------------------------

    st.divider()

    st.header("🔄 5-Fold Cross-Validation")

    st.dataframe(
        cv_results,
        use_container_width=True,
        hide_index=True
    )


    # --------------------------------------------------------
    # CV SUMMARY
    # --------------------------------------------------------

    mean_cv_r2 = cv_results["R2 Score"].mean()
    std_cv_r2 = cv_results["R2 Score"].std()

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Mean CV R²")
        st.write(
            f"### {mean_cv_r2:.2%}"
        )

    with col2:
        st.subheader("Standard Deviation")
        st.write(
            f"### {std_cv_r2:.2%}"
        )


# ============================================================
# ABOUT PROJECT
# ============================================================

elif page == "ℹ️ About Project":

    st.title("ℹ️ About Project")

    st.write(
        "A machine learning based system for estimating the "
        "fair market value of pre-owned cars."
    )

    st.divider()


    # --------------------------------------------------------
    # PROJECT OVERVIEW
    # --------------------------------------------------------

    st.header("🚗 Project Overview")

    st.write(
        """
        This project uses machine learning to estimate the market
        price of pre-owned cars based on important vehicle
        characteristics such as manufacturer, model, location,
        fuel type, transmission, engine power, distance driven,
        and car age.
        """
    )


    # --------------------------------------------------------
    # MODEL
    # --------------------------------------------------------

    st.header("🤖 Machine Learning Model")

    st.write(
        """
        The final prediction system uses a Random Forest
        Regression model trained on the provided pre-owned
        car dataset.
        """
    )


    # --------------------------------------------------------
    # VALUATION BANDING
    # --------------------------------------------------------

    st.header("💰 Valuation Banding")

    st.write(
        """
        Instead of displaying only a single predicted price,
        the application provides a fair valuation range using
        a ±5% band around the model prediction.
        """
    )

    st.info(
        "Fair Price Range = Model Prediction ± 5%"
    )


    # --------------------------------------------------------
    # TECHNOLOGIES
    # --------------------------------------------------------

    st.header("🛠️ Technologies Used")

    col1, col2 = st.columns(2)

    with col1:
        st.write("🐍 Python")
        st.write("🐼 Pandas")
        st.write("🔢 NumPy")
        st.write("🤖 Scikit-learn")

    with col2:
        st.write("🌐 Streamlit")
        st.write("💾 Joblib")
        st.write("📊 Data Visualization")
        st.write("🌲 Random Forest")


    # --------------------------------------------------------
    # PROJECT FEATURES
    # --------------------------------------------------------

    st.header("✨ Key Features")

    st.write(
        """
        • Interactive car price prediction

        • Manufacturer-based model selection

        • Dynamic car age and vehicle attribute limits

        • Fair market valuation range of ±5%

        • Lowest and highest priced car exploration

        • Dataset and model analytics

        • Machine learning model comparison

        • 5-fold cross-validation analysis
        """
    )


    # --------------------------------------------------------
    # PROJECT PURPOSE
    # --------------------------------------------------------

    st.header("🎯 Project Purpose")

    st.write(
        """
        The purpose of this project is to demonstrate how
        machine learning can be applied to real-world
        pre-owned car price estimation and provide users
        with an easy-to-use interactive interface.
        """
    )