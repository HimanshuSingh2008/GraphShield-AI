import { useEffect, useState } from 'react'
import FeatureImportance from './FeatureImportance'
import ModelMetrics from './ModelMetrics'
import TransactionGraph from './TransactionGraph'
import './App.css'


const API = 'http://127.0.0.1:8000'

function App() {
  const [history, setHistory] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [filter, setFilter] = useState('All')
  const [search, setSearch] = useState('')

  async function loadHistory() {
    try {
      setLoading(true)
      setError('')

      const response = await fetch(`${API}/history`)

      if (!response.ok) {
        throw new Error('Unable to fetch transaction history')
      }

      const data = await response.json()
      setHistory(data.history || [])
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadHistory()
  }, [])

  const fraudCount = history.filter(
    (item) => Number(item.predicted_label) === 1,
  ).length

  const legitimateCount = history.length - fraudCount

  const averageRisk = history.length
    ? history.reduce(
        (sum, item) => sum + Number(item.fraud_probability),
        0,
      ) / history.length
    : 0

  const filteredHistory = history.filter((item) => {
    const matchesFilter =
      filter === 'All' ||
      (filter === 'Fraud' && Number(item.predicted_label) === 1) ||
      (filter === 'Legitimate' && Number(item.predicted_label) === 0)

    const matchesSearch = String(item.transaction_id)
      .toLowerCase()
      .includes(search.toLowerCase())

    return matchesFilter && matchesSearch
  })

  return (
    <div className="dashboard">
      <header className="topbar">
        <div>
          <h2>GraphShield AI</h2>
          <p>Intelligent Fraud Detection System</p>
        </div>

        <button onClick={loadHistory}>↻ Refresh Data</button>
      </header>

      <section className="welcome">
        <div>
          <h1>Prediction History</h1>
          <p>Monitor transactions and fraud detection results.</p>
        </div>
        <span className="status">● System Connected</span>
      </section>

      {error && <p className="error">{error}</p>}

      <section className="stats">
        <div className="card">
          <p>Total Transactions</p>
          <h2>{history.length}</h2>
        </div>

        <div className="card">
          <p>Fraud Detected</p>
          <h2 className="fraud">{fraudCount}</h2>
        </div>

        <div className="card">
          <p>Legitimate</p>
          <h2 className="safe">{legitimateCount}</h2>
        </div>

        <div className="card">
          <p>Average Fraud Risk</p>
          <h2>{(averageRisk * 100).toFixed(2)}%</h2>
        </div>
      </section>

      <section className="history-panel">
        <div className="panel-heading">
          <div>
            <h2>Recent Transactions</h2>
            <p>Transactions retrieved from Supabase</p>
          </div>

          <input
            type="text"
            placeholder="Search transaction ID..."
            value={search}
            onChange={(event) => setSearch(event.target.value)}
          />
        </div>

        <div className="filters">
          {['All', 'Fraud', 'Legitimate'].map((item) => (
            <button
              key={item}
              className={filter === item ? 'active' : ''}
              onClick={() => setFilter(item)}
            >
              {item}
            </button>
          ))}
        </div>

        {loading ? (
          <p className="message">Loading transactions...</p>
        ) : (
          <div className="table-wrapper">
            <table>
              <thead>
                <tr>
                  <th>Transaction ID</th>
                  <th>Amount</th>
                  <th>Fraud Probability</th>
                  <th>Prediction</th>
                  <th>Model</th>
                  <th>Date</th>
                </tr>
              </thead>

              <tbody>
                {filteredHistory.map((item) => (
                  <tr key={item.transaction_id}>
                    <td>#{item.transaction_id}</td>
                    <td>₹{Number(item.amount).toLocaleString('en-IN')}</td>
                    <td>
                      <div className="risk">
                        <div className="risk-bar">
                          <span
                            style={{
                              width: `${Math.min(
                                100,
                                Math.max(
                                  0,
                                  Number(item.fraud_probability) * 100,
                                ),
                              )}%`,
                            }}
                          />
                        </div>
                        {(Number(item.fraud_probability) * 100).toFixed(2)}%
                      </div>
                    </td>
                    <td>
                      <span
                        className={
                          Number(item.predicted_label) === 1
                            ? 'badge fraud-bg'
                            : 'badge safe-bg'
                        }
                      >
                        {Number(item.predicted_label) === 1
                          ? 'Fraud'
                          : 'Legitimate'}
                      </span>
                    </td>
                    <td>{item.model_version}</td>
                    <td>
                      {item.created_at
                        ? new Date(item.created_at).toLocaleString()
                        : '—'}
                    </td>
                  </tr>
                ))}

                {filteredHistory.length === 0 && (
                  <tr>
                    <td colSpan="6">No transactions found.</td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* Phase 8: Transaction Network Graph */}
      <TransactionGraph />

      <ModelMetrics />
      <FeatureImportance />

    </div>
  )
}

export default App
