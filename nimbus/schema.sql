CREATE TABLE IF NOT EXISTS schema_info (
  id int PRIMARY KEY,
  version int NOT NULL
);
INSERT INTO schema_info (id, version) VALUES (1, 1) ON CONFLICT (id) DO NOTHING;

CREATE TABLE IF NOT EXISTS conversations (
  id uuid PRIMARY KEY,
  namespace text NOT NULL,
  user_id text NOT NULL,
  tenant_id text NOT NULL,
  title text,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS conversations_owner ON conversations (namespace, user_id);

CREATE TABLE IF NOT EXISTS requests (
  id uuid PRIMARY KEY,
  kind text NOT NULL DEFAULT 'chat',
  conversation_id uuid REFERENCES conversations (id) ON DELETE CASCADE,
  namespace text NOT NULL,
  user_id text NOT NULL,
  idempotency_key text,
  attempt int NOT NULL DEFAULT 1,
  content_hash text,
  user_text text,
  status text NOT NULL,
  stop_reason text,
  error text,
  config_name text NOT NULL,
  config_version text NOT NULL,
  trace_id text,
  answer_text text,
  partial_text text,
  metrics jsonb NOT NULL DEFAULT '{}'::jsonb,
  context_snapshot jsonb,
  created_at timestamptz NOT NULL DEFAULT now(),
  finished_at timestamptz
);
CREATE UNIQUE INDEX IF NOT EXISTS requests_one_running ON requests (conversation_id) WHERE status = 'running';
CREATE UNIQUE INDEX IF NOT EXISTS requests_idem ON requests (namespace, user_id, conversation_id, idempotency_key, attempt)
  WHERE idempotency_key IS NOT NULL;
CREATE INDEX IF NOT EXISTS requests_ns ON requests (namespace, created_at);

CREATE TABLE IF NOT EXISTS messages (
  id bigserial PRIMARY KEY,
  conversation_id uuid NOT NULL REFERENCES conversations (id) ON DELETE CASCADE,
  request_id uuid REFERENCES requests (id) ON DELETE CASCADE,
  role text NOT NULL,
  content text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS messages_conv ON messages (conversation_id, id);

CREATE TABLE IF NOT EXISTS request_events (
  id bigserial PRIMARY KEY,
  request_id uuid NOT NULL REFERENCES requests (id) ON DELETE CASCADE,
  kind text NOT NULL,
  data jsonb NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS request_events_req ON request_events (request_id, id);

CREATE TABLE IF NOT EXISTS memories (
  memory_id uuid PRIMARY KEY,
  namespace text NOT NULL,
  user_id text NOT NULL,
  key text NOT NULL,
  value text NOT NULL,
  version int NOT NULL,
  deleted boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS memories_key ON memories (namespace, user_id, key);

CREATE TABLE IF NOT EXISTS memory_versions (
  memory_id uuid NOT NULL REFERENCES memories (memory_id) ON DELETE CASCADE,
  version int NOT NULL,
  value text NOT NULL,
  deleted boolean NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (memory_id, version)
);

CREATE TABLE IF NOT EXISTS proposals (
  id uuid PRIMARY KEY,
  namespace text NOT NULL,
  user_id text NOT NULL,
  tenant_id text NOT NULL,
  conversation_id uuid NOT NULL REFERENCES conversations (id) ON DELETE CASCADE,
  request_id uuid,
  payload jsonb NOT NULL,
  content_hash text NOT NULL,
  status text NOT NULL,
  ticket_id text,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS proposals_conv ON proposals (conversation_id, created_at);

CREATE TABLE IF NOT EXISTS confirmations (
  namespace text NOT NULL,
  user_id text NOT NULL,
  idempotency_key text NOT NULL,
  proposal_id uuid NOT NULL,
  content_hash text NOT NULL,
  request_id uuid,
  status text NOT NULL,
  result jsonb,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (namespace, user_id, idempotency_key)
);

CREATE TABLE IF NOT EXISTS kb_documents (
  corpus text NOT NULL,
  document_id text NOT NULL,
  version int NOT NULL,
  title text NOT NULL,
  text text NOT NULL,
  scope text NOT NULL,
  tenant_id text,
  status text NOT NULL,
  source_kind text NOT NULL,
  content_hash text NOT NULL,
  is_current boolean NOT NULL DEFAULT false,
  indexed_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (corpus, document_id, version)
);

CREATE TABLE IF NOT EXISTS kb_chunks (
  corpus text NOT NULL,
  chunk_id text NOT NULL,
  document_id text NOT NULL,
  version int NOT NULL,
  idx int NOT NULL,
  text text NOT NULL,
  char_start int NOT NULL,
  char_end int NOT NULL,
  point_id uuid NOT NULL,
  PRIMARY KEY (corpus, chunk_id)
);
CREATE INDEX IF NOT EXISTS kb_chunks_doc ON kb_chunks (corpus, document_id, version);

CREATE TABLE IF NOT EXISTS kb_index_state (
  corpus text PRIMARY KEY,
  index_version text NOT NULL,
  details jsonb NOT NULL,
  updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS faults (
  namespace text NOT NULL,
  kind text NOT NULL,
  remaining int NOT NULL,
  PRIMARY KEY (namespace, kind)
);
