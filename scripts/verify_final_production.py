import os
import sys
import time
from pathlib import Path

# Force offline mode for local model weights
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.core.config import get_settings
from backend.app.storage.database import get_connection
from backend.app.tenants.context import TenantContext
from backend.app.tenants.repository import SQLiteTenantRepository
from backend.app.indexing.dependencies import get_tenant_vector_store, get_embedding_provider
from backend.app.tenants.search_adapter import TenantSearchService
from backend.app.auth.dependencies import _default_encrypted_storage

print("======================================================================", flush=True)
print("SeaSearch — Final Production Verification", flush=True)
print("======================================================================", flush=True)

settings = get_settings()
print(f"1. Settings Loaded: AppName='{settings.app_name}', Env='{settings.app_env}'", flush=True)

# 2. SQLite Database & Data Integrity
conn = get_connection(settings.sqlite_db_path)
repo = SQLiteTenantRepository(conn)
tenant_id = '36c53838-d7f3-4303-8817-d0278df29c53'
user_id = '37b78c89-e719-4676-9b2d-e619ecb5b856'
telegram_user_id = 6228499704
context = TenantContext(tenant_id=tenant_id, user_id=user_id, telegram_user_id=telegram_user_id)

msg_count = conn.execute("SELECT COUNT(*) FROM telegram_messages WHERE tenant_id = ?", (tenant_id,)).fetchone()[0]
chat_count = conn.execute("SELECT COUNT(*) FROM telegram_chats WHERE tenant_id = ?", (tenant_id,)).fetchone()[0]
assert msg_count >= 259, f"Expected >= 259 messages, found {msg_count}"
assert chat_count == 86, f"Expected 86 chats, found {chat_count}"
print(f"2. Database Integrity: {msg_count} messages, {chat_count} chats verified for active tenant.", flush=True)

# 3. Encrypted Telegram Session Vault
decrypted_session = _default_encrypted_storage.retrieve_session("usr_6228499704")
assert len(decrypted_session) > 0, "Failed to decrypt Telegram session!"
print(f"3. Session Security: Encrypted MTProto session ('usr_6228499704.enc') verified & decryptable (length={len(decrypted_session)}).", flush=True)

# 4. Model Loading & Embedding Inference
t0 = time.perf_counter()
embed_prov = get_embedding_provider(settings)
vec = embed_prov.embed_query("feedback bot builder")
t_embed = (time.perf_counter() - t0) * 1000
assert len(vec) == 1024, f"Expected 1024-dim vector, got {len(vec)}"
print(f"4. BGE-M3 Singleton Model: Inference verified in {t_embed:.1f}ms (Dimension: {len(vec)}).", flush=True)

# 5. ChromaDB Vector Store
vec_store = get_tenant_vector_store(settings)
raw_vecs = vec_store.query_vectors(context, query_embedding=vec, limit=10)
assert len(raw_vecs) > 0, "No vectors retrieved from ChromaDB!"
print(f"5. ChromaDB Vector Store: Retrieved {len(raw_vecs)} semantic candidates from active collection.", flush=True)

# 6. Semantic Search with Content-Quality Penalty
search_service = TenantSearchService(tenant_repo=repo, vector_store=vec_store)
sem_results = search_service.search_semantic(context, query_embedding=vec, limit=5, query="feedback bot builder")
assert len(sem_results) > 0, "Semantic search returned empty results!"
top_msg = repo.get_message(context, sem_results[0].document_id)
assert top_msg is not None, "Failed to retrieve top message record!"
print(f"6. Semantic Search: Top rank -> '{top_msg.text[:55]}...' (Raw Score: {sem_results[0].raw_score:.4f}).", flush=True)

# 7. Lexical FTS5 Search
lex_results = search_service.search_lexical(context, query="feedback bot builder", limit=5)
assert len(lex_results) > 0, "Lexical FTS5 search returned empty results!"
print(f"7. Lexical FTS5 Search: Top BM25 rank -> Doc ID '{lex_results[0].document_id}' (Raw Score: {lex_results[0].raw_score:.4f}).", flush=True)

# 8. Hybrid Search (RRF Fusion)
hybrid_results = search_service.search_hybrid(
    context,
    query="feedback bot builder",
    query_embedding=vec,
    limit=5,
)
assert len(hybrid_results) > 0, "Hybrid search returned empty results!"
print(f"8. Hybrid Search (RRF): Retrieved {len(hybrid_results)} fused results (Top score: {hybrid_results[0].retrieval_score:.4f}, Preview: '{hybrid_results[0].message_preview[:50]}...').", flush=True)

# 9. Outbox & Synchronization Checkpoints
completed_outbox = conn.execute("SELECT COUNT(*) FROM indexing_outbox WHERE tenant_id = ? AND status = 'completed'", (tenant_id,)).fetchone()[0]
assert completed_outbox >= 259, f"Expected >=259 completed outbox events, found {completed_outbox}"
print(f"9. Continuous Indexing Pipeline: Outbox healthy ({completed_outbox} completed for active tenant).", flush=True)

conn.close()
print("======================================================================", flush=True)
print("SUCCESS: ALL 9 FINAL PRODUCTION VERIFICATION CHECKS PASSED!", flush=True)
print("======================================================================", flush=True)
