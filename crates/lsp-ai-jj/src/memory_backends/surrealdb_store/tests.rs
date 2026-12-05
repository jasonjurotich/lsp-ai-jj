use super::*;
use serde_json::json;

fn config(name: &str, loc: &str) -> SurrealDbConfig {
  serde_json::from_value(json!({
    "endpoint": "mem://",
    "table_name": "code_chunks",
    "embedding_model_name": name,
    "model_onnx_location": loc,
    "embedding_dimension": 384
  }))
  .expect("config")
}

#[test]
fn define_model_only_takes_safe_literals() {
  assert!(define_model_sql(&config("ml::minilm", "file:///m.onnx")).is_ok());
  assert!(define_model_sql(&config("ml::x; REMOVE DB", "/m.onnx")).is_err());
  assert!(define_model_sql(&config("ml::minilm", "/m'.onnx")).is_err());
}

/// The delete and rename statements run unchanged on the SurrealDB 4
/// engine, with every value bound.
#[tokio::test]
async fn delete_and_rename_run_on_v4() {
  let db = connect("mem://").await.expect("connect");
  db.use_ns("t").use_db("t").await.expect("use");
  db.query("CREATE code_chunks SET text = 'a', uri = 'file:///a.rs'")
    .await
    .and_then(|r| r.check())
    .expect("seed");
  db.query("UPDATE type::table($tb) SET uri = $new WHERE uri = $old;")
    .bind(("tb", "code_chunks".to_string()))
    .bind(("new", "file:///b.rs".to_string()))
    .bind(("old", "file:///a.rs".to_string()))
    .await
    .and_then(|r| r.check())
    .expect("rename");
  let mut r = db
    .query("SELECT text FROM type::table($tb) WHERE uri = $uri")
    .bind(("tb", "code_chunks".to_string()))
    .bind(("uri", "file:///b.rs".to_string()))
    .await
    .expect("select");
  let rows: Vec<ChunkResult> = r.take(0).expect("take");
  assert_eq!(rows.len(), 1);
  db.query("DELETE type::table($tb) WHERE uri = $uri;")
    .bind(("tb", "code_chunks".to_string()))
    .bind(("uri", "file:///b.rs".to_string()))
    .await
    .and_then(|r| r.check())
    .expect("delete");
}
