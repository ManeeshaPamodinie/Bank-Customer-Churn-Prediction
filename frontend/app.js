const API_BASE_URL = "http://127.0.0.1:8000";

let churnChart = null;
let modelChart = null;

const SAMPLE_STAY_CUSTOMER = {
  Age: 29,
  Gender: "Male",
  Marital_Status: "Married",
  Education_Level: "O/L",
  Branch_City: "Jaffna",
  Account_Type: "Savings",
  Card_Type: "Gold",
  Tenure_Years: 10,
  Num_Of_Products: 2,
  Credit_Score: 623,
  Balance_LKR: 1006643.29,
  Monthly_Salary_LKR: 73200,
  Has_Loan: "Yes",
  Complaints_Last_Year: 0,
  Is_Active_Member: "Yes",
};

const SAMPLE_CHURN_CUSTOMER = {
  Age: 50,
  Gender: "Male",
  Marital_Status: "Divorced",
  Education_Level: "Masters",
  Branch_City: "Jaffna",
  Account_Type: "Savings",
  Card_Type: "Gold",
  Tenure_Years: 8,
  Num_Of_Products: 1,
  Credit_Score: 636,
  Balance_LKR: 222106.47,
  Monthly_Salary_LKR: 199700,
  Has_Loan: "No",
  Complaints_Last_Year: 5,
  Is_Active_Member: "No",
};

document.addEventListener("DOMContentLoaded", () => {
  setupNavigation();
  setupFormHandlers();
  checkBackendHealth();
  loadOverviewData();
  loadModelPerformance();
});

function setupNavigation() {
  const links = document.querySelectorAll(".nav-link");
  links.forEach((link) => {
    link.addEventListener("click", () => {
      links.forEach((item) => item.classList.remove("active"));
      link.classList.add("active");
    });
  });
}

async function checkBackendHealth() {
  const pill = document.getElementById("api-status");
  const text = document.getElementById("api-status-text");

  try {
    const response = await fetch(`${API_BASE_URL}/api/health`);
    if (!response.ok) throw new Error("Health check failed");
    pill.className = "status-pill status-online";
    text.textContent = "API Connected";
  } catch {
    pill.className = "status-pill status-offline";
    text.textContent = "API Offline";
  }
}

async function loadOverviewData() {
  try {
    const response = await fetch(`${API_BASE_URL}/api/overview`);
    if (!response.ok) throw new Error("Failed to load overview");
    const data = await response.json();

    document.getElementById("kpi-total").textContent = data.total_customers.toLocaleString();
    document.getElementById("kpi-stayed").textContent = data.stayed_customers.toLocaleString();
    document.getElementById("kpi-stayed-rate").textContent = `${data.stayed_rate}% retained`;
    document.getElementById("kpi-churned").textContent = data.churned_customers.toLocaleString();
    document.getElementById("kpi-churn-rate").textContent = `${data.churn_rate}%`;
    document.getElementById("highlight-split").textContent =
      `${data.stayed_customers.toLocaleString()} Stayed (${data.stayed_rate}%) / ${data.churned_customers.toLocaleString()} Churned (${data.churn_rate}%)`;

    renderChurnDistributionChart(data.stayed_customers, data.churned_customers);
  } catch (error) {
    console.error("Overview error:", error);
  }
}

function renderChurnDistributionChart(stayed, churned) {
  const ctx = document.getElementById("churnDistributionChart").getContext("2d");
  if (churnChart) churnChart.destroy();

  churnChart = new Chart(ctx, {
    type: "doughnut",
    data: {
      labels: ["Stayed (0)", "Churned (1)"],
      datasets: [
        {
          data: [stayed, churned],
          backgroundColor: ["#10b981", "#f43f5e"],
          borderColor: "#111827",
          borderWidth: 3,
          hoverOffset: 6,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      cutout: "64%",
      plugins: {
        legend: {
          position: "bottom",
          labels: {
            color: "#cbd5e1",
            padding: 18,
            usePointStyle: true,
            font: { size: 13, weight: "600" },
          },
        },
        tooltip: {
          callbacks: {
            label: (context) => {
              const total = stayed + churned;
              const val = context.raw;
              const pct = ((val / total) * 100).toFixed(2);
              return ` ${context.label}: ${val.toLocaleString()} (${pct}%)`;
            },
          },
        },
      },
    },
  });
}

async function loadModelPerformance() {
  try {
    const response = await fetch(`${API_BASE_URL}/api/model-performance`);
    if (!response.ok) throw new Error("Failed to load model performance");
    const data = await response.json();

    renderMetricsTable(data.models);
    renderModelComparisonChart(data.models);
    document.getElementById("model-selection-note").textContent = data.selection_reason;
  } catch (error) {
    console.error("Model performance error:", error);
    document.getElementById("metrics-table-body").innerHTML =
      '<tr><td colspan="5" class="table-loading">Unable to load metrics. Ensure FastAPI backend is running.</td></tr>';
  }
}

function renderMetricsTable(models) {
  const tbody = document.getElementById("metrics-table-body");
  tbody.innerHTML = models
    .map((m) => {
      const rowClass = m.selected ? "selected-row" : "";
      const tag = m.selected ? '<span class="model-tag">Selected</span>' : "";
      return `
        <tr class="${rowClass}">
          <td>${m.model}${tag}</td>
          <td>${(m.accuracy * 100).toFixed(2)}%</td>
          <td>${(m.precision_churn * 100).toFixed(2)}%</td>
          <td>${(m.recall_churn * 100).toFixed(2)}%</td>
          <td>${(m.f1_churn * 100).toFixed(2)}%</td>
        </tr>
      `;
    })
    .join("");
}

function renderModelComparisonChart(models) {
  const ctx = document.getElementById("modelComparisonChart").getContext("2d");
  if (modelChart) modelChart.destroy();

  const labels = models.map((m) => m.model);
  const toPercent = (val) => Number((val * 100).toFixed(2));

  modelChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Accuracy",
          data: models.map((m) => toPercent(m.accuracy)),
          backgroundColor: "#1d4ed8",
          borderRadius: 5,
        },
        {
          label: "Precision (Churn)",
          data: models.map((m) => toPercent(m.precision_churn)),
          backgroundColor: "#0ea5e9",
          borderRadius: 5,
        },
        {
          label: "Recall (Churn)",
          data: models.map((m) => toPercent(m.recall_churn)),
          backgroundColor: "#059669",
          borderRadius: 5,
        },
        {
          label: "F1-Score (Churn)",
          data: models.map((m) => toPercent(m.f1_churn)),
          backgroundColor: "#f59e0b",
          borderRadius: 5,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: {
          beginAtZero: true,
          max: 100,
          ticks: {
            color: "#94a3b8",
            callback: (value) => `${value}%`,
          },
          grid: {
            color: "#1e293b",
          },
        },
        x: {
          ticks: {
            color: "#cbd5e1",
          },
          grid: {
            display: false,
          },
        },
      },
      plugins: {
        legend: {
          position: "bottom",
          labels: {
            color: "#cbd5e1",
            usePointStyle: true,
            padding: 14,
          },
        },
        tooltip: {
          callbacks: {
            label: (ctx) => ` ${ctx.dataset.label}: ${ctx.raw}%`,
          },
        },
      },
    },
  });
}

function setupFormHandlers() {
  const form = document.getElementById("prediction-form");
  const sampleStayBtn = document.getElementById("btn-sample-stay");
  const sampleChurnBtn = document.getElementById("btn-sample-churn");
  const resetBtn = document.getElementById("reset-btn");

  sampleStayBtn.addEventListener("click", () => populateForm(SAMPLE_STAY_CUSTOMER));
  sampleChurnBtn.addEventListener("click", () => populateForm(SAMPLE_CHURN_CUSTOMER));

  resetBtn.addEventListener("click", () => {
    document.getElementById("result-placeholder").classList.remove("hidden");
    document.getElementById("result-content").classList.add("hidden");
    document.getElementById("result-error").classList.add("hidden");
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    await handlePredictSubmit(form);
  });
}

function populateForm(sample) {
  Object.entries(sample).forEach(([key, value]) => {
    const field = document.getElementById(key);
    if (field) field.value = value;
  });
}

async function handlePredictSubmit(form) {
  const predictBtn = document.getElementById("predict-btn");
  const errorBox = document.getElementById("result-error");
  errorBox.classList.add("hidden");

  const formData = new FormData(form);
  const payload = {
    Age: Number(formData.get("Age")),
    Gender: formData.get("Gender"),
    Marital_Status: formData.get("Marital_Status"),
    Education_Level: formData.get("Education_Level"),
    Branch_City: formData.get("Branch_City"),
    Account_Type: formData.get("Account_Type"),
    Card_Type: formData.get("Card_Type"),
    Tenure_Years: Number(formData.get("Tenure_Years")),
    Num_Of_Products: Number(formData.get("Num_Of_Products")),
    Credit_Score: Number(formData.get("Credit_Score")),
    Balance_LKR: Number(formData.get("Balance_LKR")),
    Monthly_Salary_LKR: Number(formData.get("Monthly_Salary_LKR")),
    Has_Loan: formData.get("Has_Loan"),
    Complaints_Last_Year: Number(formData.get("Complaints_Last_Year")),
    Is_Active_Member: formData.get("Is_Active_Member"),
  };

  predictBtn.disabled = true;
  predictBtn.textContent = "Predicting...";

  try {
    const response = await fetch(`${API_BASE_URL}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      const errData = await response.json().catch(() => ({}));
      throw new Error(errData.detail || `Prediction request failed (${response.status})`);
    }

    const result = await response.json();
    displayPredictionResult(result);
  } catch (error) {
    errorBox.textContent = `Error: ${error.message}. Make sure the FastAPI server is running on ${API_BASE_URL}.`;
    errorBox.classList.remove("hidden");
  } finally {
    predictBtn.disabled = false;
    predictBtn.textContent = "Predict Churn";
  }
}

function displayPredictionResult(result) {
  document.getElementById("result-placeholder").classList.add("hidden");
  document.getElementById("result-content").classList.remove("hidden");

  const isChurn = result.prediction === 1;
  const indicator = document.getElementById("result-indicator");
  const icon = document.getElementById("result-icon");
  const label = document.getElementById("result-label");
  const probability = document.getElementById("result-probability");
  const progressBar = document.getElementById("result-progress-bar");
  const stayProb = document.getElementById("result-stay-prob");
  const guidance = document.getElementById("result-guidance");

  indicator.className = `result-indicator ${isChurn ? "is-churn" : "is-stay"}`;
  icon.textContent = isChurn ? "!" : "✓";
  label.textContent = result.prediction_label;

  const churnPct = result.churn_percentage.toFixed(2);
  const stayPct = (result.stay_probability * 100).toFixed(2);

  probability.textContent = `${churnPct}%`;
  stayProb.textContent = `${stayPct}%`;

  progressBar.className = `progress-bar ${isChurn ? "is-churn" : "is-stay"}`;
  progressBar.style.width = `${Math.min(100, Math.max(0, result.churn_percentage))}%`;

  guidance.textContent = isChurn
    ? "High churn risk detected. Consider proactive retention outreach, fee waivers, or relationship manager follow-up."
    : "Low churn risk. This customer profile aligns with retained banking customers.";
}
