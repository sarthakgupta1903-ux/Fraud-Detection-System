import json
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path
from src.prediction import (
    predict_transaction,
    predict_batch,
    model,
    review_threshold,
    block_threshold
)
import streamlit as st
import pandas as pd
from pydantic import ValidationError


def display_risk_gauge(risk_score, action):

    risk_color = {
        "APPROVE": "#00B894",
        "REVIEW": "#F39C12",
        "BLOCK": "#E74C3C"
    }[action]

    gauge = go.Figure(go.Indicator(
        mode="gauge+number",
        value=risk_score,

        number={
            "suffix": "/100",
            "valueformat": ".2f",
            "font": {"color": risk_color, "size": 42}
        },

        title={"text": "Transaction Risk Assessment"},

        gauge={
            "axis": {
                "range": [0, 100],
                "tickvals": [
                    0,
                    review_threshold * 100,
                    block_threshold * 100,
                    100
                ]
            },

            "bar": {"color": risk_color},

            "steps": [
                {
                    "range": [0, review_threshold * 100],
                    "color": "rgba(0,184,148,0.20)"
                },
                {
                    "range": [
                        review_threshold * 100,
                        block_threshold * 100
                    ],
                    "color": "rgba(243,156,18,0.20)"
                },
                {
                    "range": [block_threshold * 100, 100],
                    "color": "rgba(231,76,60,0.20)"
                }
            ]
        }
    ))

    gauge.update_layout(
        height=320,
        margin=dict(l=40, r=40, t=80, b=20),
        paper_bgcolor="rgba(0,0,0,0)"
    )

    st.plotly_chart(gauge, use_container_width=True)

def style_predictions(df):

    colors = {
        "APPROVE": "background-color: #145A32; color: white",
        "REVIEW": "background-color: #996515; color: white",
        "BLOCK": "background-color: #922B21; color: white"
    }

    priority_columns = [
        "txn_id",
        "action",
        "risk_score",
        "amount_usd",
        "amount_ratio"
    ]

    first_cols = [
        col for col in priority_columns
        if col in df.columns
    ]

    remaining_cols = [
        col for col in df.columns
        if col not in first_cols
    ]

    display_df = df[first_cols + remaining_cols]

    return display_df.style.map(
        lambda x: colors.get(x, ""),
        subset=["action"]
    ).format({
        "risk_score": "{:.2f}",
        "amount_usd": "${:,.2f}",
        "amount_ratio": "{:.2f}x"
    })


def download_sample():

    sample_path = (
        Path(__file__).resolve().parent
        / "sample_data"
        / "fraud_batch_test.csv"
    )

    if sample_path.exists():

        st.download_button(
            label="Download Sample CSV",
            data=sample_path.read_bytes(),
            file_name="sample_transactions.csv",
            mime="text/csv"
        )

    else:
        st.warning("Sample dataset unavailable.")


def load_metrics():

    metrics_path = (
        Path(__file__).resolve().parent
        / "model"
        / "evaluation_metrics.json"
    )

    with open(metrics_path, "r") as file:
        return json.load(file)










# Page configuration
st.set_page_config(
    page_title="Fraud Detection System",
    page_icon="🛡️",
    layout="wide"
)
metrics = load_metrics()
if (metrics["threshold_analysis"]["optimized_threshold"] != review_threshold or
        metrics.get("block_threshold", 0.60) != block_threshold):
    st.error("Decision thresholds differ. Export both files from the same run.")
    st.stop()
# Application heading
st.title("🛡️ Fraud Detection System")

st.caption(
    "Machine learning-powered transaction risk assessment"
)

st.divider()

# Navigation tabs
tab1, tab2, tab3 = st.tabs([
    "Single Transaction",
    "Bulk Prediction",
    "Model Performance"
])




with tab1:

    st.subheader("Transaction Risk Assessment")


    with st.form("transaction_form"):

        col1, col2, col3 = st.columns(3)

        # Transaction details
        with col1:
            st.markdown("### Transaction Details")

            amount = st.number_input(
                "Transaction Amount ($)",
                min_value=0.01,
                value=38.0
            )

            hour = st.slider(
                "Transaction Hour", 0, 23, 12
            )

            day = st.selectbox(
                "Day of Week (0–6)",
                options=list(range(7)),
                index=2
            )

            merchant = st.selectbox(
                "Merchant Category",
                [
                    "Restaurants", "Gaming", "Travel",
                    "Utilities", "Groceries", "Electronics",
                    "Luxury", "Digital Goods"
                ]
            )

            payment = st.selectbox(
                "Payment Method",
                ["Card", "Bank Transfer", "Wallet Balance"]
            )

            device = st.selectbox(
                "Device Type",
                ["Mobile", "Desktop", "Tablet"]
            )

        # Customer behaviour
        with col2:
            st.markdown("### Customer Behaviour")

            age = st.number_input(
                "Account Age (Days)",
                min_value=0,
                value=1100
            )

            txns = st.number_input(
                "Transactions in Last 24 Hours",
                min_value=0,
                value=1
            )

            avg_amount = st.number_input(
                "Average Amount in 30 Days ($)",
                min_value=0.01,
                value=44.0
            )

            failed_logins = st.number_input(
                "Failed Logins in 24 Hours",
                min_value=0,
                value=0
            )

            distance = st.number_input(
                "Distance from Home (KM)",
                min_value=0.0,
                value=5.0
            )

        # Security indicators
        with col3:
            st.markdown("### Security Indicators")

            ip_risk = st.slider(
                "IP Risk Score", 0, 100, 12
            )

            new_device = st.toggle("New Device")

            international = st.toggle(
                "International Transaction"
            )

            mismatch = st.toggle("Country Mismatch")

            first_merchant = st.toggle(
                "First-Time Merchant"
            )

        st.divider()

        submitted = st.form_submit_button(
            "Analyse Transaction",
            type="primary",
            use_container_width=True
        )
        if submitted:
            transaction = {
                "hour": hour,
                "day_of_week": day,
                "amount_usd": amount,
                "merchant_category": merchant,
                "payment_method": payment,
                "device_type": device,
                "is_new_device": int(new_device),
                "account_age_days": age,
                "txns_last_24h": txns,
                "avg_amount_30d": avg_amount,
                "failed_logins_24h": failed_logins,
                "distance_from_home_km": distance,
                "is_international": int(international),
                "country_mismatch": int(mismatch),
                "ip_risk_score": ip_risk,
                "is_first_time_merchant": int(first_merchant)
                }
            try:
                result = predict_transaction(transaction)
                risk_score = result["risk_score"]
                action = result["action"]

                st.divider()
                st.subheader("Risk Assessment Results")

                m1, m2, m3 = st.columns(3)

                with m1:
                    st.metric(
                        "Fraud Risk Score",
                        f"{risk_score:.2f}/100"
                        )

                with m2:
                    st.metric(
                        "Transaction Amount",
                        f"${amount:,.2f}"
                        )

                with m3:
                    st.metric(
                        "Amount vs 30-Day Average",
                        f"{amount / avg_amount:.2f}x"
                        )
                display_risk_gauge(risk_score, action)

            
                
                if action == "APPROVE":
                    st.success(
                        "✅ APPROVE — Low-risk transaction."
                        )

                elif action == "REVIEW":
                    st.warning(
                        "⚠️ REVIEW — Additional verification recommended."
                        )

                else:
                    st.error(
                        "🚨 BLOCK — High-risk transaction flagged."
                        ) 
                st.caption(
                        "Simulated decision for demonstration purposes. "
                        "Risk scores are model estimates."
                        )

            except ValidationError as e:
                for error in e.errors():
                    st.error(
                        f"{error['loc'][0]}: {error['msg']}"
                        )

            except ValueError as e:
                st.error(str(e))

with tab2:
    download_sample()

    st.subheader("Bulk Transaction Analysis")

    st.caption(
        "Use synthetic records only. Blank account age, distance and IP risk use training medians. Results are simulated."
    )

    uploaded_file = st.file_uploader(
        "Upload Transaction Dataset",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            df = pd.read_csv(uploaded_file, dtype={"txn_id": str})


            with st.expander("Preview Uploaded Data"):
                st.dataframe(
                    df.head(10),
                    use_container_width=True
                )

            # Generate predictions
            with st.spinner("Analysing transactions..."):
                results = predict_batch(df)
                st.success(
                    f"Successfully loaded {len(df):,} transactions."
                    )

            st.divider()

            st.subheader("Risk Summary")

            # Calculate KPIs
            total = len(results)

            approved = (results["action"] == "APPROVE").sum()

            review = (results["action"] == "REVIEW").sum()

            blocked = (results["action"] == "BLOCK").sum()

            # Display KPIs
            k1, k2, k3, k4 = st.columns(4)

            k1.metric("Total Transactions", f"{total:,}")
            k2.metric("🟢 Approved", f"{approved:,}")
            k3.metric("🟡 Review", f"{review:,}")
            k4.metric("🔴 Blocked", f"{blocked:,}")

            st.divider()

            # Filter transactions
            selected_action = st.selectbox(
                "Filter by Decision",
                ["ALL", "APPROVE", "REVIEW", "BLOCK"]
            )

            if selected_action == "ALL":
                filtered = results
            else:
                filtered = results[
                    results["action"] == selected_action
                ]

            st.dataframe(
                style_predictions(filtered.head(500)),
                use_container_width=True,
                hide_index=True
            )

            st.caption("Preview limited to 500 rows. Download includes all filtered rows.")
            # Download results
            safe = filtered.copy()
            for name in safe.select_dtypes(include=["object", "string"]):
                safe[name] = safe[name].map(
                    lambda x: "'" + x if isinstance(x, str) and x.lstrip().startswith(("=", "+", "-", "@")) else x
                )
            csv = safe.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download Prediction Results",
                data=csv,
                file_name="fraud_predictions.csv",
                mime="text/csv",
                type="primary"
            )

        except (ValueError, pd.errors.ParserError) as e:
            st.error(str(e))

with tab3:

    st.subheader("Model Performance & Methodology")

    dataset = metrics["dataset"]
    training = metrics["training"]
    models = metrics["baseline_models"]
    analysis = metrics["threshold_analysis"]

    tuned = models["Tuned Random Forest"]

    default = analysis["default_results"]
    optimized = analysis["optimized_results"]

    default_threshold = analysis["default_threshold"]
    optimized_threshold = analysis["optimized_threshold"]

    cost_reduction = (
        (default["cost"] - optimized["cost"])
        / default["cost"] * 100
        if default["cost"] else None
    )
    st.caption(
        f"Evaluation of the tuned Random Forest classifier "
        f"on {training['test_size']:,} held-out transactions."
    )

    # Performance KPIs
    k1, k2, k3, k4 = st.columns(4)

    k1.metric("ROC-AUC", f"{tuned['ROC_AUC']:.3f}")

    k2.metric(
        "Average Precision",
        f"{tuned['PR_AUC']:.3f}"
    )

    recall = optimized["TP"] / (
        optimized["TP"] + optimized["FN"]
    )

    k3.metric(
        f"Recall at {optimized_threshold}",
        f"{recall:.2%}"
    )

    k4.metric(
        "Estimated Cost Reduction",
        f"{cost_reduction:.2f}%"
        if cost_reduction is not None else "N/A"
    )

    # Dataset overview
    d1, d2, d3, d4 = st.columns(4)

    d1.metric(
        "Total Transactions",
        f"{dataset['rows_kept']:,}"
    )

    d2.metric(
        "Fraudulent Transactions",
        f"{dataset['fraud_count']:,}"
    )

    d3.metric(
        "Fraud Rate",
        f"{dataset['fraud_rate']:.2%}"
    )

    d4.metric(
        "Training Features",
        training["input_features"]
    )
    # Model comparison
    st.subheader("Model Comparison")

    comparison = pd.DataFrame([
        {
            "Model": name,
            "Average Precision": values["PR_AUC"],
            "ROC-AUC": values["ROC_AUC"]
        }
        for name, values in models.items()
    ])

    comparison = comparison.sort_values(
        "Average Precision",
        ascending=False
    )

    st.dataframe(
        comparison,
        hide_index=True,
        use_container_width=True
    )

    fig_model = px.bar(
        comparison.sort_values("Average Precision"),
        x="Average Precision",
        y="Model",
        orientation="h",
        text_auto=".3f",
        color_discrete_sequence=["#00B894"]
    )

    fig_model.update_layout(
        height=400,
        xaxis_title="Average Precision",
        yaxis_title=None,
        margin=dict(l=10, r=60, t=20, b=20)
    )

    fig_model.update_traces(
        textposition="outside",
        cliponaxis=False
    )

    st.plotly_chart(
        fig_model,
        use_container_width=True
    )

    st.info(
        "Average precision was prioritised because only "
        f"{dataset['fraud_rate']:.2%} of transactions were fraudulent. "
        f"{comparison.iloc[0]['Model']} achieved the highest "
        "test average precision among the evaluated models."
    )

    st.caption(
        "Metrics represent the recorded notebook evaluation. "
        "Cost reduction is estimated under the binary "
        "classification cost assumptions."
    )
    st.divider()

    st.subheader("Threshold Optimization")

    def threshold_metrics(data):

        return [
            f"{data['TP'] / (data['TP'] + data['FP']):.2%}" if data['TP'] + data['FP'] else "N/A",
            f"{data['TP'] / (data['TP'] + data['FN']):.2%}" if data['TP'] + data['FN'] else "N/A",
            f"{data['TP']:,}",
            f"{data['TN']:,}",
            f"{data['FP']:,}",
            f"{data['FN']:,}",
            f"${data['cost']:,.0f}"
        ]

    threshold_comparison = pd.DataFrame({

        "Metric": [
            "Precision",
            "Recall",
            "True Positives",
            "True Negatives",
            "False Positives",
            "False Negatives",
            "Estimated Cost"
        ],

        f"Default ({default_threshold:.2f})":
            threshold_metrics(default),

        f"Optimized ({optimized_threshold:.2f})":
            threshold_metrics(optimized)
    })
    st.dataframe(
        threshold_comparison,
        hide_index=True,
        use_container_width=True
    )
    st.subheader("Confusion Matrix Comparison")

    def create_matrix(data):

        return pd.DataFrame(
            [
                [data["TN"], data["FP"]],
                [data["FN"], data["TP"]]
            ],
            columns=[
                "Predicted Genuine",
                "Predicted Fraud"
            ],
            index=[
                "Actual Genuine",
                "Actual Fraud"
            ]
        )

    left, right = st.columns(2)

    with left:

        st.markdown(
            f"#### Default Threshold — {default_threshold:.2f}"
        )

        st.table(create_matrix(default))

    with right:

        st.markdown(
            f"#### Optimized Threshold — {optimized_threshold:.2f}"
        )

        st.table(create_matrix(optimized))
    st.subheader("Simulated three-way decisions")
    policy = pd.DataFrame.from_dict(metrics["decision_summary"], orient="index")
    policy["Genuine"] = policy["transactions"] - policy["frauds"]
    st.table(policy)
    st.caption(f"Review starts at {review_threshold:.2f}. Blocking starts at {block_threshold:.2f}, a manual policy choice.")
    st.subheader("Financial Impact Simulator")
    st.caption("Binary comparison only. Changing costs compares two fixed thresholds and leaves application decisions unchanged.")

    st.caption(
        "Adjust the assumed costs to compare "
        "the two evaluated decision thresholds."
    )

    c1, c2 = st.columns(2)

    with c1:
        fn_cost = st.number_input(
            "Cost per missed fraud ($)",
            min_value=0,
            value=int(analysis["cost_fn"])
        )

    with c2:
        fp_cost = st.number_input(
            "Cost per false positive ($)",
            min_value=0,
            value=int(analysis["cost_fp"])
        )
    # Calculate estimated costs
    default_cost = (
        default["FN"] * fn_cost
        + default["FP"] * fp_cost
    )

    optimized_cost = (
        optimized["FN"] * fn_cost
        + optimized["FP"] * fp_cost
    )

    savings = default_cost - optimized_cost

    reduction = (
        savings / default_cost * 100
        if default_cost > 0 else None
    )

    # Display financial KPIs
    f1, f2, f3, f4 = st.columns(4)

    f1.metric(
        f"Cost at {default_threshold:.2f}",
        f"${default_cost:,.0f}"
    )

    f2.metric(
        f"Cost at {optimized_threshold:.2f}",
        f"${optimized_cost:,.0f}"
    )
    f3.metric(
        "Estimated Savings" if savings >= 0
        else "Additional Cost",
        f"${abs(savings):,.0f}"
    )
    f4.metric(
        "Cost Reduction" if savings >= 0
        else "Cost Increase",
        f"{abs(reduction):.2f}%"
        if reduction is not None else "N/A"
    )

    # Cost visualization
    cost_df = pd.DataFrame({
        "Threshold": [
            f"Default ({default_threshold:.2f})",
            f"Optimized ({optimized_threshold:.2f})"
        ],
        "Estimated Cost": [
            default_cost,
            optimized_cost
        ]
    })

    st.bar_chart(
        cost_df.set_index("Threshold"),
        color="#3498DB"
    )

    # Dynamic recommendation
    if savings > 0:

        st.success(
            f"Threshold {optimized_threshold:.2f} reduces "
            f"estimated costs by ${savings:,.0f}."
        )

    elif savings < 0:

        st.warning(
            f"Threshold {default_threshold:.2f} reduces "
            f"estimated costs by ${abs(savings):,.0f}."
        )

    else:
        st.info("Both thresholds have equal estimated costs.")

    st.caption(
        "Simulation uses held-out confusion matrices "
        "and assumed unit costs. Actual financial impact "
        "and manual review costs have not been measured."
    )
    st.divider()

    st.subheader("Feature Importance")

    st.caption(
        "Top 10 features by Random Forest impurity-based importance."
    )

    # Extract fitted preprocessing transformer
    preprocessor = model.named_steps["pre"]

    # Extract trained Random Forest
    classifier = model.named_steps["model"]

    # Get transformed feature names
    feature_names = (
        preprocessor.get_feature_names_out()
    )

    # Get feature importances
    importances = classifier.feature_importances_

    # Create dataframe
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    })

    # Remove preprocessing prefixes
    importance_df["Feature"] = (
        importance_df["Feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
    )

    # Select top 10 features
    top_features = (
        importance_df
        .sort_values("Importance", ascending=False)
        .head(10)
    )

    # Visualization
    fig_importance = px.bar(
        top_features.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        text_auto=".2%",
        color_discrete_sequence=["#F39C12"]
    )

    fig_importance.update_layout(
        height=450,
        xaxis_title="Feature Importance",
        yaxis_title=None,
        xaxis_tickformat=".0%",
        margin=dict(l=10, r=60, t=20, b=20)
    )

    fig_importance.update_traces(
        textposition="outside",
        cliponaxis=False
    )

    st.plotly_chart(
        fig_importance,
        use_container_width=True
    )

    st.info(
        "Feature importance measures how much each feature "
        "contributes to impurity reduction across the forest. "
        "It does not establish causation or explain an "
        "individual transaction's prediction."
    )