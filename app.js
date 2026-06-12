/*
  app.js
  This file handles the interactivity on our webpage. It reads user inputs,
  makes requests to our Python API, updates the status displays, and draws
  the predictions on the Chart.js graph.
*/

// --- CONFIGURATION ---
// Automatically detect where to send API calls.
// If running locally, point to the local server (http://127.0.0.1:8000).
// If deployed on Vercel, use a relative path (/api/predict) which routes through vercel.json.
let apiEndpoint = "/api/predict";
if (window.location.protocol === "file:" || window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1") {
  apiEndpoint = "http://127.0.0.1:8000/api/predict";
}

// Global variable to hold our Chart.js instance so we can modify it later
let forecastChart = null;

// --- INITIALIZATION ON PAGE LOAD ---
window.addEventListener("DOMContentLoaded", () => {
  // Set default datetime input to current time
  const datetimeInput = document.getElementById("datetime");
  const now = new Date();
  
  // Format local date to 'YYYY-MM-DDTHH:MM' required by datetime-local input
  const year = now.getFullYear();
  const month = String(now.getMonth() + 1).padStart(2, '0');
  const day = String(now.getDate()).padStart(2, '0');
  const hours = String(now.getHours()).padStart(2, '0');
  const minutes = String(now.getMinutes()).padStart(2, '0');
  
  datetimeInput.value = `${year}-${month}-${day}T${hours}:${minutes}`;

  // Initialize the empty line chart
  initializeChart();

  // Set up event listeners for our buttons
  document.getElementById("btn-submit").addEventListener("click", calculateSingleDemand);
  document.getElementById("btn-chart-generate").addEventListener("click", generate24HourCycle);
});

// --- SCENARIO PRESETS LOADER ---
function loadPreset(presetType) {
  // Pre-defined weather configurations representing common scenarios
  const presets = {
    heatwave: { temp: 45.0, dwpt: 16.0, rhum: 20, pres: 1002.0, wspd: 12.0, wdir: 280 },
    monsoon: { temp: 33.0, dwpt: 29.0, rhum: 85, pres: 1005.0, wspd: 15.0, wdir: 120 },
    winter: { temp: 15.0, dwpt: 5.0, rhum: 50, pres: 1018.0, wspd: 8.0, wdir: 320 },
    pleasant: { temp: 24.0, dwpt: 11.0, rhum: 45, pres: 1012.0, wspd: 10.0, wdir: 200 }
  };

  const config = presets[presetType];
  if (config) {
    // Populate form fields with selected preset
    document.getElementById("temp").value = config.temp;
    document.getElementById("dwpt").value = config.dwpt;
    document.getElementById("rhum").value = config.rhum;
    document.getElementById("pres").value = config.pres;
    document.getElementById("wspd").value = config.wspd;
    document.getElementById("wdir").value = config.wdir;

    // Automatically trigger prediction
    calculateSingleDemand();
  }
}

// --- SINGLE POWER DEMAND CALCULATION ---
async function calculateSingleDemand() {
  const loadingText = document.getElementById("loading-text");
  const resultValue = document.getElementById("result-value");
  const statusBadge = document.getElementById("status-badge");
  const recommendationBox = document.getElementById("grid-recommendation");
  const recTitle = document.getElementById("recommendation-title");
  const recDesc = document.getElementById("recommendation-desc");

  // Show loading indicator
  loadingText.style.display = "block";

  // Read current values from the form inputs
  const requestBody = {
    datetime: document.getElementById("datetime").value.replace('T', ' ') + ':00',
    temp: parseFloat(document.getElementById("temp").value),
    dwpt: parseFloat(document.getElementById("dwpt").value),
    rhum: parseFloat(document.getElementById("rhum").value),
    pres: parseFloat(document.getElementById("pres").value),
    wspd: parseFloat(document.getElementById("wspd").value),
    wdir: parseInt(document.getElementById("wdir").value)
  };

  try {
    // Call the Python API via POST request
    const response = await fetch(apiEndpoint, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(requestBody)
    });

    if (!response.ok) {
      throw new Error(`API returned an error: ${response.statusText}`);
    }

    const data = await response.json();

    // Hide loading indicator
    loadingText.style.display = "none";

    // Update predicted MW value
    resultValue.textContent = data.prediction_mw;

    // Update Alert status badge classes and text
    statusBadge.className = `status-badge ${data.color_class}`;
    statusBadge.textContent = data.status;

    // Update Operations Advisory panel
    recommendationBox.className = `grid-recommendation ${data.color_class}`;
    recTitle.textContent = `Grid Operations Advisory (${data.status})`;
    recDesc.textContent = data.recommendation;

  } catch (error) {
    loadingText.style.display = "none";
    alert(`Could not connect to model: ${error.message}. Make sure your local Python server is running (port 8000).`);
    console.error(error);
  }
}

// --- SIMULATED 24-HOUR FORECAST GENERATION ---
async function generate24HourCycle() {
  const loadingText = document.getElementById("loading-text");
  if (!forecastChart) return;

  loadingText.style.display = "block";
  loadingText.textContent = "Simulating diurnal weather cycle and querying model for 24 hours...";

  // Get date selected in inputs (ignoring the specific hour/minute selected)
  const dtVal = document.getElementById("datetime").value;
  if (!dtVal) {
    alert("Please select a date first.");
    loadingText.style.display = "none";
    return;
  }

  const selectedDate = dtVal.split('T')[0]; // "YYYY-MM-DD"
  
  // Read base weather parameters entered by the user
  const baseTemp = parseFloat(document.getElementById("temp").value);
  const baseHum = parseFloat(document.getElementById("rhum").value);
  const baseDwpt = parseFloat(document.getElementById("dwpt").value);
  const basePres = parseFloat(document.getElementById("pres").value);
  const baseWspd = parseFloat(document.getElementById("wspd").value);
  const baseWdir = parseInt(document.getElementById("wdir").value);

  // Prepare list of promises (requests) for each hour of the day (0 to 23)
  const promises = [];

  for (let h = 0; h < 24; h++) {
    // 1. Simulate a realistic weather fluctuation pattern:
    // Temperature usually drops overnight (min around 5 AM) and peaks in the afternoon (max around 3 PM)
    const timeOffset = h - 9; // Offset peak to 3 PM (9 hours past 6 AM baseline)
    const wave = Math.sin((Math.PI * timeOffset) / 12);
    
    const simTemp = baseTemp + 5.0 * wave; // Temperature fluctuates by +/- 5 degrees
    const simHum = Math.max(10, Math.min(100, baseHum - 15 * wave)); // Humidity moves opposite to temperature
    const simDwpt = baseDwpt + 1.0 * wave; // Slight fluctuation in dew point

    // Format target hour datetime string
    const hourStr = String(h).padStart(2, '0');
    const targetDatetime = `${selectedDate} ${hourStr}:00:00`;

    // Construct JSON request body
    const requestBody = {
      datetime: targetDatetime,
      temp: parseFloat(simTemp.toFixed(1)),
      dwpt: parseFloat(simDwpt.toFixed(1)),
      rhum: Math.round(simHum),
      pres: basePres,
      wspd: baseWspd,
      wdir: baseWdir
    };

    // Push fetch call promise to the list
    promises.push(
      fetch(apiEndpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(requestBody)
      }).then(res => {
        if (!res.ok) throw new Error("API call failed");
        return res.json();
      })
    );
  }

  try {
    // Execute all 24 requests concurrently for maximum speed
    const results = await Promise.all(promises);
    
    // Extract predictions list
    const predictions = results.map(r => r.prediction_mw);

    // Update the Line Chart data
    forecastChart.data.datasets[0].data = predictions;
    forecastChart.update();

    loadingText.style.display = "none";
    loadingText.textContent = "Querying predictive machine learning model...";
  } catch (error) {
    loadingText.style.display = "none";
    loadingText.textContent = "Querying predictive machine learning model...";
    alert(`Failed to complete 24-hour simulation: ${error.message}`);
    console.error(error);
  }
}

// --- CHART.JS INITIALIZATION ---
function initializeChart() {
  const ctx = document.getElementById("forecast-chart").getContext("2d");
  
  // Hours labels: "12 AM", "1 AM", etc.
  const hoursLabels = [
    "12 AM", "1 AM", "2 AM", "3 AM", "4 AM", "5 AM", "6 AM", "7 AM", "8 AM", "9 AM", "10 AM", "11 AM",
    "12 PM", "1 PM", "2 PM", "3 PM", "4 PM", "5 PM", "6 PM", "7 PM", "8 PM", "9 PM", "10 PM", "11 PM"
  ];

  // Create new line chart
  forecastChart = new Chart(ctx, {
    type: "line",
    data: {
      labels: hoursLabels,
      datasets: [{
        label: "Predicted Load (MW)",
        data: [], // Starts empty, filled on "Generate 24h Cycle" click
        borderColor: "#3b82f6",       // Professional neutral blue line color
        backgroundColor: "rgba(59, 130, 246, 0.08)", // Transparent blue filling under the line
        borderWidth: 3,
        tension: 0.35,                 // Gives the line a smooth curve
        fill: true,
        pointBackgroundColor: "#3b82f6",
        pointBorderColor: "#fff",
        pointRadius: 4,
        pointHoverRadius: 6
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: {
          display: false // Hide legend to keep the UI clean
        },
        tooltip: {
          callbacks: {
            label: function(context) {
              return ` ${context.parsed.y.toFixed(2)} MW`;
            }
          }
        }
      },
      scales: {
        x: {
          grid: {
            display: false // Hide vertical grid lines
          },
          ticks: {
            font: { size: 10 },
            color: "#94a3b8" // Slate text for axes labels in dark mode
          }
        },
        y: {
          grid: {
            color: "#334155" // Dark slate grid lines for dark mode
          },
          ticks: {
            font: { size: 10 },
            color: "#94a3b8", // Slate text for axes labels in dark mode
            callback: function(value) {
              return value + " MW";
            }
          }
        }
      }
    }
  });
}
