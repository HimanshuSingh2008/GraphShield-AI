import { useEffect, useMemo, useState } from 'react'
import ForceGraph2D from 'react-force-graph-2d'

const API = 'http://127.0.0.1:8000'

function TransactionGraph() {
  const [graphData, setGraphData] = useState({ nodes: [], links: [] })
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [selectedNode, setSelectedNode] = useState(null)
  const [selectedEdge, setSelectedEdge] = useState(null)
  const [fraudOnly, setFraudOnly] = useState(false)
  const [accountSearch, setAccountSearch] = useState('')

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
        links: (data.edges || []).map((edge) => ({ ...edge })),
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

  const filteredData = useMemo(() => {
    const links = graphData.links.filter(
      (link) => !fraudOnly || link.is_fraud,
    )

    const connectedAccounts = new Set()

    links.forEach((link) => {
      connectedAccounts.add(
        typeof link.source === 'object' ? link.source.id : link.source,
      )
      connectedAccounts.add(
        typeof link.target === 'object' ? link.target.id : link.target,
      )
    })

    const nodes = graphData.nodes.filter((node) =>
      connectedAccounts.has(node.id),
    )

    return { nodes, links }
  }, [graphData, fraudOnly])

  const searchMatch = accountSearch.trim().toLowerCase()

  const matchingAccounts = filteredData.nodes.filter((node) =>
    node.id.toLowerCase().includes(searchMatch),
  )

  function getAccountId(account) {
    return typeof account === 'object' ? account.id : account
  }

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
        <span>Accounts: {filteredData.nodes.length}</span>
        <span>Transactions: {filteredData.links.length}</span>
        <span className="fraud-text">
          Fraudulent: {filteredData.links.filter((e) => e.is_fraud).length}
        </span>
      </div>

      <div className="graph-controls">
        <input
          type="text"
          placeholder="Search account ID..."
          value={accountSearch}
          onChange={(event) => setAccountSearch(event.target.value)}
        />

        <button
          className={fraudOnly ? 'active' : ''}
          onClick={() => {
            setFraudOnly(!fraudOnly)
            setSelectedEdge(null)
            setSelectedNode(null)
          }}
        >
          {fraudOnly ? 'Show All Transactions' : 'Fraud Only'}
        </button>

        {accountSearch && (
          <button onClick={() => setAccountSearch('')}>
            Clear Search
          </button>
        )}
      </div>

      {searchMatch && (
        <p className="search-result">
          {matchingAccounts.length} matching account(s) found.
          Matching accounts are highlighted in the graph.
        </p>
      )}

      <div className="graph-container">
        <ForceGraph2D
          graphData={filteredData}
          width={1000}
          height={600}
          backgroundColor="#080f1e"
          nodeLabel={(node) =>
            `Account: ${node.id}\nOutgoing: ${node.outgoing_count}\nIncoming: ${node.incoming_count}`
          }
          nodeColor={(node) => {
            if (selectedNode?.id === node.id) return '#facc15'
            if (searchMatch && node.id.toLowerCase().includes(searchMatch)) {
              return '#a78bfa'
            }
            return '#38bdf8'
          }}
          nodeRelSize={5}
          linkColor={(link) =>
            link.is_fraud ? '#ef4444' : '#38bdf8'
          }
          linkWidth={(link) => (link.is_fraud ? 2.5 : 0.8)}
          linkDirectionalArrowLength={4}
          linkDirectionalArrowRelPos={1}
          enableNodeDrag
          enableZoomInteraction
          enablePanInteraction
          onNodeClick={(node) => {
            setSelectedNode(node)
            setSelectedEdge(null)
          }}
          onLinkClick={(link) => {
            setSelectedEdge(link)
            setSelectedNode(null)
          }}
          cooldownTicks={100}
        />
      </div>

      {selectedNode && (
        <div className="node-details">
          <h3>Account Details</h3>
          <p><strong>Account ID:</strong> {selectedNode.id}</p>
          <p><strong>Outgoing Transactions:</strong> {selectedNode.outgoing_count}</p>
          <p><strong>Incoming Transactions:</strong> {selectedNode.incoming_count}</p>
          <p>
            <strong>Total Sent:</strong> ₹
            {Number(selectedNode.total_sent).toLocaleString('en-IN')}
          </p>
          <p>
            <strong>Total Received:</strong> ₹
            {Number(selectedNode.total_received).toLocaleString('en-IN')}
          </p>

          <button onClick={() => setSelectedNode(null)}>Close</button>
        </div>
      )}

      {selectedEdge && (
        <div className="node-details transaction-details">
          <h3>Transaction Details</h3>

          <p><strong>Transaction ID:</strong> {selectedEdge.id}</p>
          <p>
            <strong>Sender:</strong> {getAccountId(selectedEdge.source)}
          </p>
          <p>
            <strong>Receiver:</strong> {getAccountId(selectedEdge.target)}
          </p>
          <p>
            <strong>Amount:</strong> ₹
            {Number(selectedEdge.amount).toLocaleString('en-IN')}
          </p>
          <p>
            <strong>Transaction Type:</strong> {selectedEdge.transaction_type}
          </p>
          <p><strong>Step:</strong> {selectedEdge.step}</p>
          <p>
            <strong>Fraud Status:</strong>{' '}
            <span className={selectedEdge.is_fraud ? 'fraud-text' : 'safe-text'}>
              {selectedEdge.is_fraud ? 'Fraudulent' : 'Legitimate'}
            </span>
          </p>

          <button onClick={() => setSelectedEdge(null)}>Close</button>
        </div>
      )}

      <div className="graph-legend">
        <span>🔴 Fraudulent Transaction</span>
        <span>🔵 Legitimate Transaction</span>
        <span>🟣 Matching Account</span>
        <span>🟡 Selected Account</span>
      </div>
    </section>
  )
}

export default TransactionGraph