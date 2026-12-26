from pathlib import Path

from src.demo_data import load_synthetic_dashboard_data


def test_synthetic_dashboard_data_is_dashboard_ready_and_contains_no_contact_fields():
    data = load_synthetic_dashboard_data()
    customers = data["customers"]
    loans = data["loan_applications"]
    scored_applications = data["scored_applications"]
    scored_customers = data["scored_customers"]

    assert data["source"] == "Synthetic demo data (no real customer records)"
    assert customers["customer_id"].str.startswith("DEMO-C-").all()
    assert loans["application_id"].str.startswith("DEMO-A-").all()
    assert {"Low Risk", "Medium Risk", "High Risk"} == set(
        scored_customers["risk_category"]
    )
    assert set(loans["approval_status"]) == {"Approved", "Rejected", "Under Review"}
    assert scored_applications["risk_score"].between(0, 100).all()
    assert not {"first_name", "last_name", "email", "phone"}.intersection(customers.columns)


def test_dashboard_runs_on_synthetic_data_when_local_csvs_are_missing(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    from src import config

    monkeypatch.setattr(config, "get_database_url", lambda pooled=False: None)
    monkeypatch.setattr(config, "resolve_path", lambda path: tmp_path / str(path))

    app_path = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"
    app = AppTest.from_file(app_path, default_timeout=15).run()

    assert not app.exception
    assert "Synthetic demo data" in app.sidebar.caption[0].value
