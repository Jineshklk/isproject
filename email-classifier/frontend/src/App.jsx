import React, { useState, useRef, useEffect } from "react";
import "./App.css";
import * as THREE from "three";
import NET from "./vanta.net.min"; // Make sure to download the NET Vanta file


function App() {
  const [inputText, setInputText] = useState("");
  const [prediction, setPrediction] = useState(null);
  const [probabilities, setProbabilities] = useState(null);
  const [highlightedText, setHighlightedText] = useState("");
  const [spamScore, setSpamScore] = useState(0);
  const [loading, setLoading] = useState(false);
  const [history, setHistory] = useState([]);
  const [batchResults, setBatchResults] = useState([]);
  const fileInputRef = useRef();
  const vantaRef = useRef(null);
  const [vantaEffect, setVantaEffect] = useState(null);

  // Initialize Vanta background
  useEffect(() => {
    if (!vantaEffect) {
      setVantaEffect(
        NET({
          el: vantaRef.current,
          THREE,
          color: 0xff3399,
          backgroundColor: 0x111122,
          points: 10,
          maxDistance: 20,
          spacing: 15,
          showDots: true,
        })
      );
    }
    return () => {
      if (vantaEffect) vantaEffect.destroy();
    };
  }, [vantaEffect]);

  const handlePredict = async () => {
    if (!inputText) return;
    setLoading(true);
    try {
      const res = await fetch("http://127.0.0.1:5000/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: inputText }),
      });
      const data = await res.json();
      setPrediction(data.prediction);
      setProbabilities(data.probabilities);
      setHighlightedText(data.highlighted_text);
      setSpamScore(data.spam_score);

      // Update history (keep last 10)
      const newEntry = {
        text: inputText,
        prediction: data.prediction,
        probabilities: data.probabilities,
      };
      setHistory((prev) => [newEntry, ...prev.slice(0, 9)]);
    } catch (err) {
      console.error(err);
      alert("Server error");
    }
    setLoading(false);
  };

  const handleFileUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    setLoading(true);
    try {
      const formData = new FormData();
      formData.append("file", file);

      const res = await fetch("http://127.0.0.1:5000/predict_batch", {
        method: "POST",
        body: formData,
      });
      const data = await res.json();
      setBatchResults(data.predictions || []);
    } catch (err) {
      console.error(err);
      alert("Batch prediction error");
    }
    setLoading(false);
  };

  const copyToClipboard = () => {
    const textToCopy = `
Prediction: ${prediction}
Probabilities: ${JSON.stringify(probabilities, null, 2)}
`;
    navigator.clipboard.writeText(textToCopy);
    alert("Copied to clipboard!");
  };

  const exportCSV = () => {
    if (!batchResults.length) return;
    const headers = ["text", "prediction", ...Object.keys(batchResults[0].probabilities)];
    const rows = batchResults.map((r) => [
      r.text,
      r.prediction,
      ...Object.values(r.probabilities),
    ]);

    let csvContent = [headers, ...rows].map((e) => e.join(",")).join("\n");
    const blob = new Blob([csvContent], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "batch_predictions.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="app-container" ref={vantaRef}>
      <div className="overlay"></div>
      <div className="content-box">
        <h1 className="heading">📧 Email / SMS Multi-Class Classifier</h1>

        <textarea
          className="text-area"
          rows="5"
          placeholder="Paste your email or SMS text here..."
          value={inputText}
          onChange={(e) => setInputText(e.target.value)}
        />

        <button className="predict-btn" onClick={handlePredict} disabled={loading}>
          {loading ? <span className="loader"></span> : "🔮 Predict"}
        </button>

        <input
          type="file"
          accept=".txt,.csv"
          ref={fileInputRef}
          className="file-input"
          onChange={handleFileUpload}
        />

        {prediction && (
          <div className="result-box">
            <h2 className="result-title">Predicted Class</h2>
            <p className="predicted">{prediction}</p>

            <h2 className="result-title">Spam Score</h2>
            <div className="spam-meter">
              <div className="spam-fill" style={{ width: `${spamScore}%` }}></div>
            </div>
            <span>{spamScore}%</span>

            {highlightedText && (
              <>
                <h2 className="result-title">Highlighted Text</h2>
                <p dangerouslySetInnerHTML={{ __html: highlightedText }}></p>
              </>
            )}

            {probabilities && (
              <>
                <h2 className="result-title">Class Probabilities</h2>
                <div className="probabilities">
                  {Object.entries(probabilities).map(([cls, prob]) => (
                    <div key={cls} className="prob-row">
                      <span className="prob-class">{cls}</span>
                      <span className="prob-value">{(prob * 100).toFixed(2)}%</span>
                    </div>
                  ))}
                </div>
              </>
            )}

            <button className="copy-btn" onClick={copyToClipboard}>
              📋 Copy Result
            </button>
          </div>
        )}

        {batchResults.length > 0 && (
          <div className="result-box">
            <h2 className="result-title">Batch Predictions ({batchResults.length})</h2>
            <button className="copy-btn" onClick={exportCSV}>
              📥 Export CSV
            </button>
            <div style={{ maxHeight: "200px", overflowY: "auto", marginTop: "10px" }}>
              {batchResults.map((r, idx) => (
                <div key={idx} className="batch-row">
                  <b>{r.prediction}</b> - {r.text.slice(0, 80)}...
                </div>
              ))}
            </div>
          </div>
        )}

        {history.length > 0 && (
          <div className="result-box">
            <h2 className="result-title">Recent Predictions</h2>
            {history.map((h, i) => (
              <div key={i} className="batch-row">
                <b>{h.prediction}</b> - {h.text.slice(0, 80)}...
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

export default App;
