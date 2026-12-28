import os
import sys
import secrets
from pathlib import Path
from datetime import date, datetime

import pandas as pd
import streamlit as st

# Resolve imports relative to this file so Streamlit Cloud can always find model.py.
PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from model import CarMaintenancePredictor


st.set_page_config(
    page_title="CarCare | Maintenance Manager",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f5f7fb; }
    [data-testid="stSidebar"] { background: #101b32; }
    [data-testid="stSidebar"] * { color: #eef3ff !important; }
    [data-testid="stSidebar"] [data-testid="stRadio"] label { padding: 7px 10px; border-radius: 8px; }
    [data-testid="stMetric"] {
        background: #ffffff; border: 1px solid #e7ebf2; padding: 17px 18px;
        border-radius: 13px; box-shadow: 0 2px 8px rgba(25, 40, 70, .04);
    }
    [data-testid="stMetricLabel"] { color: #667085; }
    [data-testid="stMetricValue"] { color: #14213d; }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff; border-radius: 13px; border-color: #e7ebf2;
    }
    .page-eyebrow { color: #5272b8; font-size: .78rem; font-weight: 700; letter-spacing: .09em; text-transform: uppercase; }
    .page-subtitle { color: #667085; margin-top: -10px; margin-bottom: 18px; }
    .status-good { color: #16865b; font-weight: 700; }
    .status-warn { color: #b7791f; font-weight: 700; }
    .small-muted { color: #667085; font-size: .85rem; }
    div.stButton > button, div.stDownloadButton > button {
        border-radius: 9px; font-weight: 600; min-height: 2.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Predictor and session data
# ---------------------------------------------------------------------------
@st.cache_resource
def get_predictor():
    """Load a compatible model or train one, returning the startup demo data."""
    predictor_instance = CarMaintenancePredictor()
    model_path = str(PROJECT_DIR / "car_maintenance_model.pkl")
    vehicles_df, services_df, fuel_logs_df, issues_df = predictor_instance.generate_synthetic_data()
    initial_data = (vehicles_df, services_df, fuel_logs_df, issues_df)

    if os.path.exists(model_path):
        try:
            predictor_instance.load_model(model_path)
            return predictor_instance, initial_data
        except Exception:
            # Pickle files can be incompatible after dependency upgrades; rebuild safely.
            pass

    features_df = predictor_instance.preprocess_data(
        vehicles_df, services_df, fuel_logs_df, issues_df
    )
    predictor_instance.train_model(features_df)
    try:
        predictor_instance.save_model(model_path)
    except Exception:
        # The in-memory model remains usable when the deployment filesystem is read-only.
        pass
    return predictor_instance, initial_data


predictor, initial_data = get_predictor()

if "data_loaded" not in st.session_state:
    vehicles_df, services_df, fuel_logs_df, issues_df = initial_data
    st.session_state.vehicles = vehicles_df.to_dict("records")
    st.session_state.services = services_df.to_dict("records")
    st.session_state.fuel_logs = fuel_logs_df.to_dict("records") if not fuel_logs_df.empty else []
    st.session_state.issues = issues_df.to_dict("records") if not issues_df.empty else []
    st.session_state.data_loaded = True

# Defensive defaults also help if a session is restored after a code update.
for state_key in ("vehicles", "services", "fuel_logs", "issues"):
    if state_key not in st.session_state:
        st.session_state[state_key] = []


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def records_frame(key):
    """Return a DataFrame for a session-state collection, including empty data."""
    return pd.DataFrame(st.session_state.get(key, []))


def find_vehicle(vehicle_id):
    return next(
        (vehicle for vehicle in st.session_state.vehicles
         if vehicle.get("vehicle_id") == vehicle_id),
        None,
    )


def vehicle_label(vehicle):
    return (
        f"{vehicle.get('make', 'Unknown')} {vehicle.get('model', 'Vehicle')} "
        f"({vehicle.get('year', '—')})"
    )


def service_date_value(service):
    return pd.to_datetime(service.get("service_date"), errors="coerce")


def get_vehicle_services(vehicle_id):
    rows = [
        service for service in st.session_state.services
        if service.get("vehicle_id") == vehicle_id
    ]
    return sorted(rows, key=lambda row: service_date_value(row), reverse=True)


def predict_maintenance_needed(vehicle_id):
    """Transparent rule-based reminder; separate from the ML prediction."""
    vehicle = find_vehicle(vehicle_id)
    if not vehicle:
        return False
    services = get_vehicle_services(vehicle_id)
    if not services:
        return True
    latest = services[0]
    last_date = service_date_value(latest)
    days_since = (pd.Timestamp.today().normalize() - last_date.normalize()).days if pd.notna(last_date) else 0
    try:
        mileage_since = float(vehicle.get("current_mileage", 0)) - float(latest.get("service_mileage", 0))
    except (TypeError, ValueError):
        mileage_since = 0
    return days_since > 180 or mileage_since > 7500


def get_prediction(vehicle_id, service_id=None):
    vehicle = find_vehicle(vehicle_id)
    if not vehicle:
        return None
    services = get_vehicle_services(vehicle_id)
    if not services:
        return None
    selected_service = next(
        (row for row in services if service_id and row.get("service_id") == service_id),
        services[0],
    )
    try:
        vehicles_data = records_frame("vehicles")
        services_data = records_frame("services")
        fuel_data = records_frame("fuel_logs")
        issues_data = records_frame("issues")
        return predictor.predict_from_ids(
            vehicle_id,
            vehicle.get("make", ""),
            vehicle.get("model", ""),
            selected_service.get("service_id"),
            vehicles_data,
            services_data,
            fuel_data,
            issues_data,
        )
    except Exception as error:
        st.error(f"Prediction could not be generated: {error}")
        return None


def format_number(value):
    try:
        return f"{float(value):,.0f}"
    except (TypeError, ValueError):
        return "—"


def format_cost(value):
    try:
        return f"${float(value):,.2f}"
    except (TypeError, ValueError):
        return "—"


def service_frame(rows):
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    preferred = [
        "service_date", "service_type", "vehicle_id", "service_mileage",
        "service_cost", "next_service_mileage", "service_id",
    ]
    columns = [column for column in preferred if column in frame.columns]
    return frame[columns] if columns else frame


def show_empty(message):
    st.info(message)


vehicles = st.session_state.vehicles
services = st.session_state.services
vehicle_count = len(vehicles)
service_count = len(services)
maintenance_count = sum(
    1 for vehicle in vehicles
    if predict_maintenance_needed(vehicle.get("vehicle_id"))
)
maintenance_vehicles = [
    vehicle for vehicle in vehicles
    if predict_maintenance_needed(vehicle.get("vehicle_id"))
]

# ---------------------------------------------------------------------------
# Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🚗 CarCare")
    st.caption("Vehicle maintenance manager")
    st.markdown("---")
    page = st.radio(
        "WORKSPACE",
        [
            "Dashboard",
            "My Vehicles",
            "Service History",
            "Analytics",
            "AI Predictions",
            "Add Vehicle",
            "Add Service",
        ],
        label_visibility="visible",
    )
    st.markdown("---")
    st.caption("Demo application · Synthetic sample data")
    st.caption("Records are stored in the current session.")


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------
if page == "Dashboard":
    st.markdown('<div class="page-eyebrow">Overview</div>', unsafe_allow_html=True)
    st.title("Your vehicle dashboard")
    st.markdown(
        '<div class="page-subtitle">A quick view of your vehicles, service activity and maintenance reminders.</div>',
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total vehicles", f"{vehicle_count:,}", help="Vehicles in this demo session")
    k2.metric("Service records", f"{service_count:,}", help="Recorded maintenance events")
    k3.metric("Needs attention", f"{maintenance_count:,}", delta="Review reminders" if maintenance_count else "All clear",
              delta_color="inverse" if maintenance_count else "normal")
    upcoming_count = sum(
        1 for row in services
        if pd.notna(service_date_value(row))
        and 0 <= (service_date_value(row) - pd.Timestamp.today().normalize()).days <= 30
    )
    k4.metric("Upcoming services", f"{upcoming_count:,}", help="Service dates in the next 30 days")

    st.markdown("### Maintenance overview")
    left, right = st.columns([1.35, 1])
    with left:
        with st.container(border=True):
            st.markdown("**Vehicles needing attention**")
            if maintenance_vehicles:
                for vehicle in maintenance_vehicles[:5]:
                    latest = get_vehicle_services(vehicle.get("vehicle_id"))
                    last = latest[0] if latest else None
                    st.markdown(f"**{vehicle_label(vehicle)}**")
                    st.caption(
                        f"VIN: {vehicle.get('vehicle_id', '—')} · "
                        f"Current mileage: {format_number(vehicle.get('current_mileage'))} miles"
                    )
                    if last:
                        st.caption(f"Last recorded service: {last.get('service_date', '—')}")
                    st.warning("Reminder: review the service history and check the vehicle.")
                    st.divider()
                if maintenance_count > 5:
                    st.caption(f"And {maintenance_count - 5} more vehicle(s) to review.")
            else:
                st.success("No vehicles currently meet the app's reminder thresholds.")
    with right:
        with st.container(border=True):
            st.markdown("**Maintenance status**")
            status_data = pd.DataFrame(
                {"Vehicles": [max(vehicle_count - maintenance_count, 0), maintenance_count]},
                index=["No current reminder", "Needs attention"],
            )
            st.bar_chart(status_data, horizontal=True, height=230)
            st.caption("Reminder rule: more than 180 days or 7,500 miles since the latest service.")

    st.markdown("### Recent activity")
    recent_services = sorted(services, key=lambda row: service_date_value(row), reverse=True)[:8]
    if recent_services:
        recent_frame = service_frame(recent_services).copy()
        if "vehicle_id" in recent_frame.columns:
            recent_frame["vehicle"] = recent_frame["vehicle_id"].map(
                lambda value: vehicle_label(find_vehicle(value) or {})
            )
            recent_frame = recent_frame.drop(columns=["vehicle_id"])
        if "service_cost" in recent_frame.columns:
            recent_frame["service_cost"] = recent_frame["service_cost"].map(format_cost)
        st.dataframe(recent_frame, width="stretch", hide_index=True)
    else:
        show_empty("No service records yet. Add a service record to see activity here.")


# ---------------------------------------------------------------------------
# Vehicles
# ---------------------------------------------------------------------------
elif page == "My Vehicles":
    st.markdown('<div class="page-eyebrow">Garage</div>', unsafe_allow_html=True)
    st.title("My vehicles")
    st.markdown('<div class="page-subtitle">Browse your vehicles and inspect their maintenance records.</div>',
                unsafe_allow_html=True)
    if not vehicles:
        show_empty("No vehicles found. Use Add Vehicle to create your first record.")
    else:
        query = st.text_input("Search vehicles", placeholder="Search by make, model or VIN")
        filtered = [
            vehicle for vehicle in vehicles
            if query.lower() in " ".join(str(vehicle.get(field, "")) for field in
                                         ("make", "model", "vehicle_id", "year")).lower()
        ]
        if not filtered:
            show_empty("No vehicles match that search.")
        for start in range(0, len(filtered), 3):
            cols = st.columns(3)
            for col, vehicle in zip(cols, filtered[start:start + 3]):
                with col:
                    with st.container(border=True):
                        st.markdown(f"#### 🚘 {vehicle_label(vehicle)}")
                        st.caption(f"VIN · {vehicle.get('vehicle_id', '—')}")
                        st.metric("Current mileage", f"{format_number(vehicle.get('current_mileage'))} mi")
                        st.caption(
                            f"Fuel: {vehicle.get('fuel_type', '—')}  ·  "
                            f"Engine: {vehicle.get('engine_type', '—')}"
                        )
                        if predict_maintenance_needed(vehicle.get("vehicle_id")):
                            st.warning("Maintenance reminder")
                        else:
                            st.success("No current reminder")
        st.markdown("### Vehicle details")
        selected_id = st.selectbox(
            "Choose a vehicle",
            [vehicle.get("vehicle_id") for vehicle in filtered],
            format_func=lambda value: vehicle_label(find_vehicle(value) or {}),
        )
        selected_vehicle = find_vehicle(selected_id)
        if selected_vehicle:
            detail_a, detail_b, detail_c = st.columns(3)
            detail_a.metric("Model year", str(selected_vehicle.get("year", "—")))
            detail_b.metric("Fuel type", str(selected_vehicle.get("fuel_type", "—")))
            detail_c.metric("Engine", str(selected_vehicle.get("engine_type", "—")))
            st.markdown("**Service history**")
            rows = get_vehicle_services(selected_id)
            if rows:
                frame = service_frame(rows).copy()
                if "service_cost" in frame.columns:
                    frame["service_cost"] = frame["service_cost"].map(format_cost)
                st.dataframe(frame, width="stretch", hide_index=True)
            else:
                show_empty("No service history is available for this vehicle.")
            fuel_rows = [
                row for row in st.session_state.fuel_logs
                if row.get("vehicle_id") == selected_id
            ]
            with st.expander("Fuel logs"):
                if fuel_rows:
                    st.dataframe(pd.DataFrame(fuel_rows), width="stretch", hide_index=True)
                else:
                    st.caption("No fuel logs are available.")


# ---------------------------------------------------------------------------
# Service history
# ---------------------------------------------------------------------------
elif page == "Service History":
    st.markdown('<div class="page-eyebrow">Records</div>', unsafe_allow_html=True)
    st.title("Service history")
    st.markdown('<div class="page-subtitle">Search, filter and export recorded maintenance activity.</div>',
                unsafe_allow_html=True)
    if not services:
        show_empty("No service records are available yet.")
    else:
        frame = service_frame(services).copy()
        frame["_date"] = pd.to_datetime(frame["service_date"], errors="coerce")
        f1, f2, f3 = st.columns([1.2, 1, 1])
        with f1:
            search = st.text_input("Search records", placeholder="Service type or VIN")
        with f2:
            vehicle_options = ["All vehicles"] + [v.get("vehicle_id") for v in vehicles]
            vehicle_filter = st.selectbox(
                "Vehicle",
                vehicle_options,
                format_func=lambda value: "All vehicles" if value == "All vehicles"
                else vehicle_label(find_vehicle(value) or {}),
            )
        with f3:
            type_options = ["All service types"] + sorted(
                frame["service_type"].dropna().astype(str).unique().tolist()
            )
            type_filter = st.selectbox("Service type", type_options)
        filtered_frame = frame.copy()
        if search:
            mask = (
                filtered_frame.astype(str).apply(
                    lambda column: column.str.contains(search, case=False, na=False)
                ).any(axis=1)
            )
            filtered_frame = filtered_frame[mask]
        if vehicle_filter != "All vehicles":
            filtered_frame = filtered_frame[filtered_frame["vehicle_id"] == vehicle_filter]
        if type_filter != "All service types":
            filtered_frame = filtered_frame[filtered_frame["service_type"].astype(str) == type_filter]
        filtered_frame = filtered_frame.sort_values("_date", ascending=False, na_position="last")
        display_frame = filtered_frame.drop(columns=["_date"])
        if "service_cost" in display_frame.columns:
            display_frame["service_cost"] = display_frame["service_cost"].map(format_cost)
        st.caption(f"Showing {len(display_frame):,} of {len(services):,} records")
        st.dataframe(display_frame, width="stretch", hide_index=True)
        export_frame = filtered_frame.drop(columns=["_date"])
        st.download_button(
            "⬇️ Download filtered records (CSV)",
            data=export_frame.to_csv(index=False).encode("utf-8"),
            file_name="car_service_history.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# Analytics
# ---------------------------------------------------------------------------
elif page == "Analytics":
    st.markdown('<div class="page-eyebrow">Insights</div>', unsafe_allow_html=True)
    st.title("Maintenance analytics")
    st.markdown('<div class="page-subtitle">Explore service spending and maintenance patterns in your demo data.</div>',
                unsafe_allow_html=True)
    if not services:
        show_empty("Add service records to generate analytics.")
    else:
        analytics_df = pd.DataFrame(services)
        analytics_df["service_date"] = pd.to_datetime(analytics_df["service_date"], errors="coerce")
        analytics_df["service_cost"] = pd.to_numeric(analytics_df["service_cost"], errors="coerce").fillna(0)
        valid = analytics_df.dropna(subset=["service_date"]).copy()
        total_cost = analytics_df["service_cost"].sum()
        avg_cost = analytics_df["service_cost"].mean() if not analytics_df.empty else 0
        a, b, c = st.columns(3)
        a.metric("Recorded service spend", format_cost(total_cost))
        b.metric("Average service cost", format_cost(avg_cost))
        c.metric("Service types", str(analytics_df["service_type"].nunique()))
        chart_left, chart_right = st.columns(2)
        with chart_left:
            with st.container(border=True):
                st.markdown("**Monthly service spending**")
                if not valid.empty:
                    monthly = valid.assign(month=valid["service_date"].dt.to_period("M").astype(str))
                    monthly_cost = monthly.groupby("month")["service_cost"].sum().sort_index()
                    st.bar_chart(monthly_cost, height=280)
                else:
                    st.caption("No valid service dates are available.")
        with chart_right:
            with st.container(border=True):
                st.markdown("**Services by category**")
                category_counts = analytics_df["service_type"].fillna("Unspecified").value_counts()
                st.bar_chart(category_counts, height=280)
        st.markdown("**Spending by vehicle**")
        if "vehicle_id" in analytics_df.columns:
            by_vehicle = analytics_df.groupby("vehicle_id")["service_cost"].sum().sort_values(ascending=False)
            by_vehicle.index = [
                vehicle_label(find_vehicle(value) or {"vehicle_id": value})
                for value in by_vehicle.index
            ]
            st.bar_chart(by_vehicle, height=280)


# ---------------------------------------------------------------------------
# AI prediction
# ---------------------------------------------------------------------------
elif page == "AI Predictions":
    st.markdown('<div class="page-eyebrow">Machine learning</div>', unsafe_allow_html=True)
    st.title("Maintenance predictions")
    st.markdown(
        '<div class="page-subtitle">Generate an illustrative model prediction from a vehicle and its service history.</div>',
        unsafe_allow_html=True,
    )
    if not vehicles:
        show_empty("Add a vehicle before generating a prediction.")
    else:
        selected_vehicle_id = st.selectbox(
            "Select vehicle",
            [vehicle.get("vehicle_id") for vehicle in vehicles],
            format_func=lambda value: vehicle_label(find_vehicle(value) or {}),
        )
        related_services = get_vehicle_services(selected_vehicle_id)
        if not related_services:
            st.warning("This vehicle has no service records. Add a service record before predicting.")
        else:
            selected_service_id = st.selectbox(
                "Service record",
                [row.get("service_id") for row in related_services],
                format_func=lambda value: next(
                    (f"{row.get('service_date')} · {row.get('service_type')} · {value}"
                     for row in related_services if row.get("service_id") == value),
                    str(value),
                ),
            )
            if st.button("Run maintenance prediction", type="primary"):
                result = get_prediction(selected_vehicle_id, selected_service_id)
                if result is not None:
                    st.session_state.last_prediction = result
                    st.session_state.last_prediction_vehicle = selected_vehicle_id
            result = st.session_state.get("last_prediction")
            if result and st.session_state.get("last_prediction_vehicle") == selected_vehicle_id:
                st.markdown("### Prediction result")
                if result.get("needs_maintenance"):
                    st.error("Maintenance may be needed")
                else:
                    st.success("The model did not flag an immediate maintenance need")
                p1, p2, p3 = st.columns(3)
                p1.metric("Suggested category", str(result.get("maintenance_type", "—")).replace("_", " ").title())
                p2.metric("Model confidence", f"{float(result.get('confidence', 0) or 0) * 100:.1f}%")
                p3.metric("Battery health estimate", f"{result.get('battery_health', '—')}%")
                with st.container(border=True):
                    st.markdown("**Additional model output**")
                    h1, h2, h3 = st.columns(3)
                    h1.metric("Tire wear status", str(result.get("tire_wear_status", "—")))
                    h2.metric("Next likely failure", str(result.get("next_failure", "—")))
                    probability = result.get("failure_probability", 0)
                    try:
                        h3.metric("Failure probability estimate", f"{float(probability) * 100:.0f}%")
                    except (TypeError, ValueError):
                        h3.metric("Failure probability estimate", "—")
                st.caption(
                    "These results come from a model trained on synthetic demonstration data. "
                    "They are not a verified diagnosis, calibrated risk score or substitute for a mechanic."
                )
            st.info(
                "The dashboard's maintenance reminders are rule-based (180 days / 7,500 miles). "
                "The prediction above is generated separately by the Random Forest model."
            )


# ---------------------------------------------------------------------------
# Add vehicle
# ---------------------------------------------------------------------------
elif page == "Add Vehicle":
    st.markdown('<div class="page-eyebrow">Garage</div>', unsafe_allow_html=True)
    st.title("Add a vehicle")
    st.markdown('<div class="page-subtitle">Enter the basic details to add a vehicle to this session.</div>',
                unsafe_allow_html=True)
    with st.container(border=True):
        with st.form("add_vehicle_form", clear_on_submit=True):
            left, right = st.columns(2)
            with left:
                make = st.text_input("Make", placeholder="e.g. Toyota")
                model_name = st.text_input("Model", placeholder="e.g. Camry")
                year = st.number_input(
                    "Model year", min_value=1990, max_value=datetime.now().year + 1,
                    value=min(2020, datetime.now().year), step=1,
                )
            with right:
                mileage = st.number_input("Current mileage (miles)", min_value=0, value=0, step=500)
                fuel_type = st.selectbox("Fuel type", ["Gasoline", "Diesel", "Hybrid", "Electric"])
                engine_type = st.selectbox("Engine type", ["I4", "V6", "V8", "Turbocharged", "Electric"])
            submitted = st.form_submit_button("Add vehicle", type="primary")
            if submitted:
                if not make.strip() or not model_name.strip():
                    st.error("Please enter both the vehicle make and model.")
                else:
                    new_vehicle_id = (
                        predictor.generate_vin()
                        if hasattr(predictor, "generate_vin")
                        else f"VIN{secrets.token_hex(7).upper()}"
                    )
                    st.session_state.vehicles.append({
                        "vehicle_id": new_vehicle_id,
                        "make": make.strip(),
                        "model": model_name.strip(),
                        "year": int(year),
                        "current_mileage": int(mileage),
                        "fuel_type": fuel_type,
                        "engine_type": engine_type,
                    })
                    st.success(f"{make.strip()} {model_name.strip()} was added successfully.")
                    st.caption(f"Vehicle ID: {new_vehicle_id}")


# ---------------------------------------------------------------------------
# Add service
# ---------------------------------------------------------------------------
elif page == "Add Service":
    st.markdown('<div class="page-eyebrow">Maintenance log</div>', unsafe_allow_html=True)
    st.title("Add a service record")
    st.markdown('<div class="page-subtitle">Keep your vehicle maintenance history up to date.</div>',
                unsafe_allow_html=True)
    if not vehicles:
        st.warning("Add a vehicle before creating a service record.")
    else:
        with st.container(border=True):
            with st.form("add_service_form", clear_on_submit=True):
                vehicle_id = st.selectbox(
                    "Vehicle",
                    [vehicle.get("vehicle_id") for vehicle in vehicles],
                    format_func=lambda value: vehicle_label(find_vehicle(value) or {}),
                )
                service_type = st.selectbox(
                    "Service category",
                    [
                        "Oil Change", "Tire Rotation", "Brake Service", "Battery Check",
                        "Filter Replacement", "General Inspection", "Other",
                    ],
                )
                c1, c2 = st.columns(2)
                with c1:
                    service_date = st.date_input("Service date", value=date.today(), max_value=date.today())
                    service_mileage = st.number_input(
                        "Mileage at service (miles)", min_value=0, value=0, step=500
                    )
                with c2:
                    service_cost = st.number_input("Service cost (USD)", min_value=0.0, value=0.0, step=10.0)
                    notes = st.text_input("Notes (optional)", placeholder="Workshop, parts replaced, etc.")
                submitted = st.form_submit_button("Save service record", type="primary")
                if submitted:
                    service_id = f"SRV{secrets.token_hex(4).upper()}"
                    new_service = {
                        "service_id": service_id,
                        "vehicle_id": vehicle_id,
                        "service_type": service_type,
                        "service_date": str(service_date),
                        "service_mileage": int(service_mileage),
                        "service_cost": float(service_cost),
                        "next_service_mileage": int(service_mileage) + 5000,
                        "notes": notes.strip(),
                    }
                    st.session_state.services.append(new_service)
                    selected_vehicle = find_vehicle(vehicle_id)
                    if selected_vehicle and int(service_mileage) > int(selected_vehicle.get("current_mileage", 0)):
                        selected_vehicle["current_mileage"] = int(service_mileage)
                    st.success(f"Service record saved successfully. Reference: {service_id}")

st.markdown("---")
st.caption(
    "CarCare is a demonstration project using synthetic data. Session records are temporary "
    "and may reset when the session ends. Costs and predictions are illustrative only."
)
