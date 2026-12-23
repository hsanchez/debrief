WITH ordered AS (
  SELECT run_id, seq, tool_name, args_json, exit_code,
         LAG(tool_name) OVER run_order AS previous_tool,
         LAG(args_json) OVER run_order AS previous_args,
         LAG(exit_code) OVER run_order AS previous_exit_code
  FROM trace_spans
  WHERE kind = 'tool_result'
  WINDOW run_order AS (PARTITION BY run_id ORDER BY seq)
),
streaks AS (
  SELECT run_id, seq, tool_name, exit_code,
         SUM(CASE
           WHEN exit_code <> 0 AND previous_exit_code <> 0
             AND tool_name = previous_tool
             AND args_json IS NOT DISTINCT FROM previous_args THEN 0
           ELSE 1
         END) OVER (PARTITION BY run_id ORDER BY seq ROWS UNBOUNDED PRECEDING) AS streak
  FROM ordered
),
candidates AS (
  SELECT run_id, tool_name, MIN(seq) AS first_seq, MAX(seq) AS last_seq,
         COUNT(*) AS failed_attempts
  FROM streaks
  WHERE exit_code <> 0
  GROUP BY run_id, tool_name, streak
  HAVING COUNT(*) >= 3
  ORDER BY failed_attempts DESC, run_id, first_seq
  LIMIT 50
)
SELECT c.run_id, c.tool_name, c.first_seq, c.last_seq, c.failed_attempts,
       LEFT(s.error_text, 1600) AS evidence
FROM candidates c
JOIN trace_spans s ON s.run_id = c.run_id AND s.seq = c.last_seq
ORDER BY c.failed_attempts DESC, c.run_id, c.first_seq;
