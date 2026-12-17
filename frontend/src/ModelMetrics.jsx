import { useEffect, useState } from 'react'

const API = 'http://127.0.0.1:8000'

function ModelMetrics() {
  const [metrics, setMetrics] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    async function loadMetrics() {
      try {
        const response = await fetch(`${API}/model/metrics`)

        if (!response.ok) {
          throw new Error('Unable to load model metrics')
        }

        const data = await response.json()
        setMetrics(data)
      } catch (err) {
        setError(err.message)
      }
    }

    loadMetrics()
  }, [])

  const metricCards = [
    {
      title: 'PR-AUC',
      value: metrics ? `${(metrics.pr_auc * 100).toFixed(2)}%` : '',
    },
    {
      title: 'ROC-AUC',
      value: metrics ? `${(metrics.roc_auc * 100).toFixed(2)}%` : '',
    },
    {
      title: 'Fraud Precision',
      value: metrics ? `${(metrics.fraud_precision * 100).toFixed(2)}%` : '',
    },
    {
      title: 'Fraud Recall',
      value: metrics ? `${(metrics.fraud_recall * 100).toFixed(2)}%` : '',
    },
    {
      title: 'Fraud F1-Score',
      value: metrics ? `${(metrics.fraud_f1 * 100).toFixed(2)}%` : '',
    },
  ]

  return (
    <section className="history-panel model-metrics">
      <h2>Model Performance</h2>
      <p>
        {metrics
          ? `${metrics.model} evaluation on ${metrics.test_rows.toLocaleString()} test transactions`
          : 'Model evaluation metrics'}
      </p>

      {error && <p className="error">{error}</p>}

      {!metrics && !error && <p>Loading model performance...</p>}

      {metrics && (
        <>
          <div className="metric-grid">
            {metricCards.map((item) => (
              <div className="card metric-card" key={item.title}>
                <p>{item.title}</p>
                <h2>{item.value}</h2>
              </div>
            ))}
          </div>

          <p className="test-info">
            Fraud cases: {metrics.fraud_cases} | Decision threshold:{' '}
            {(metrics.threshold * 100).toFixed(0)}%
          </p>
        </>
      )}
    </section>
  )
}

export default ModelMetrics