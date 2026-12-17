import { useEffect, useState } from 'react'
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts'

const API = 'http://127.0.0.1:8000'

function FeatureImportance() {
  const [features, setFeatures] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  useEffect(() => {
    async function loadFeatures() {
      try {
        const response = await fetch(
          `${API}/model/feature-importance`,
        )

        if (!response.ok) {
          throw new Error('Unable to load feature importance')
        }

        const data = await response.json()
        setFeatures(data.features || [])
      } catch (err) {
        setError(err.message)
      } finally {
        setLoading(false)
      }
    }

    loadFeatures()
  }, [])

  return (
    <section className="history-panel feature-panel">
      <h2>Model Feature Importance</h2>
      <p>Random Forest — contribution of each input feature</p>

      {loading && <p>Loading feature importance...</p>}

      {error && <p className="error">{error}</p>}

      {!loading && !error && (
        <ResponsiveContainer width="100%" height={350}>
          <BarChart
            data={features}
            layout="vertical"
            margin={{ top: 10, right: 30, left: 30, bottom: 10 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="#334155" />

            <XAxis
              type="number"
              unit="%"
              stroke="#94a3b8"
            />

            <YAxis
              type="category"
              dataKey="feature"
              width={130}
              stroke="#94a3b8"
            />

            <Tooltip
              formatter={(value) => [`${value}%`, 'Importance']}
              contentStyle={{
                background: '#111c2e',
                border: '1px solid #334155',
                color: '#ffffff',
              }}
            />

            <Bar
              dataKey="percentage"
              fill="#38bdf8"
              radius={[0, 6, 6, 0]}
            />
          </BarChart>
        </ResponsiveContainer>
      )}
    </section>
  )
}

export default FeatureImportance