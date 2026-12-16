import { useEffect, useState } from 'react'
import ForceGraph2D from 'react-force-graph-2d'

const API = 'http://127.0.0.1:8000'

function TransactionGraph() {
  const [graphData, setGraphData] = useState({ nodes: [], links: [] })
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [selectedNode, setSelectedNode] = useState(null)

  async function loadGraph() {
    try {
      setLoading(true)
      setError('')

      const response = await fetch(`${API}/graph`)

      if (!response.ok) {
        throw new Error('Unable to load transaction graph')
      }

      const data = await response.json()

      setGraphData({
        nodes: data.nodes || [],
        links: (data.edges || []).map((edge) => ({
          ...edge,
          source: edge.source,
          target: edge.target,
        })),
      })
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    loadGraph()
  }, [])

  if (loading) return <p>Loading transaction graph...</p>
  if (error) return <p className="error">{error}</p>

  return (
    <section className="graph-panel">
      <div className="graph-heading">
        <div>
          <h2>Transaction Network Graph</h2>
          <p>Explore connections between accounts and transactions.</p>
        </div>

        <button onClick={loadGraph}>Refresh Graph</button>
      </div>

      <div className="graph-stats">
        <span>Accounts: {graphData.nodes.length}</span>
        <span>Transactions: {graphData.links.length}</span>
        <span className="fraud-text">
          Fraudulent: {graphData.links.filter((e) => e.is_fraud).length}
        </span>
      </div>

      <div className="graph-container">
        <ForceGraph2D
          graphData={graphData}
          width={1000}
          height={600}
          backgroundColor="#080f1e"
          nodeLabel={(node) =>
            `Account: ${node.id}\nSent: ${node.total_sent}\nReceived: ${node.total_received}`
          }
          nodeColor={(node) => {
            if (selectedNode?.id === node.id) return '#facc15'
            return '#38bdf8'
          }}
          nodeRelSize={5}
          linkColor={(link) =>
            link.is_fraud ? '#ef4444' : '#38bdf8'
          }
          linkWidth={(link) => (link.is_fraud ? 2.5 : 0.8)}
          linkDirectionalArrowLength={4}
          linkDirectionalArrowRelPos={1}
          onNodeClick={(node) => setSelectedNode(node)}
          enableNodeDrag={true}
          enableZoomInteraction={true}
          enablePanInteraction={true}
          cooldownTicks={100}
        />
      </div>

      {selectedNode && (
        <div className="node-details">
          <h3>Account Details</h3>
          <p><strong>Account ID:</strong> {selectedNode.id}</p>
          <p><strong>Outgoing Transactions:</strong> {selectedNode.outgoing_count}</p>
          <p><strong>Incoming Transactions:</strong> {selectedNode.incoming_count}</p>
          <p><strong>Total Sent:</strong> ₹{Number(selectedNode.total_sent).toLocaleString('en-IN')}</p>
          <p><strong>Total Received:</strong> ₹{Number(selectedNode.total_received).toLocaleString('en-IN')}</p>

          <button onClick={() => setSelectedNode(null)}>Close</button>
        </div>
      )}

      <div className="graph-legend">
        <span>🔴 Fraudulent Transaction</span>
        <span>🔵 Legitimate Transaction</span>
      </div>
    </section>
  )
}

export default TransactionGraph
