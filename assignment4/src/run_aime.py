import argparse
import json
import os
from typing import Any, Dict, List, Optional

from .agent import AIMEAgent
from .dataset import load_aime_dataset
from .llm_client import LLMClient


def parse_args():
    parser = argparse.ArgumentParser(description="Run AIME agent to generate predictions JSONL.")
    parser.add_argument(
        "--dataset",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "..", "data", "aime24.jsonl"),
        help="Path to AIME jsonl dataset.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(os.path.dirname(__file__), "..", "results", "predictions.jsonl"),
        help="Path to output predictions JSONL.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["baseline", "tool"],
        default="baseline",
        help="Run without tool (baseline) or with Python tool.",
    )
    parser.add_argument("--rollouts", type=int, default=4, help="Num rollouts per problem.")
    parser.add_argument("--temperature", type=float, default=0.6, help="Sampling temperature.")
    parser.add_argument("--max_steps", type=int, default=20, help="Max tool-calling steps.")
    parser.add_argument("--model", type=str, default="deepseek-chat", help="Model name.")
    parser.add_argument(
        "--api_base",
        type=str,
        default=None,
        help="OpenAI-compatible base URL (default uses env or DeepSeek).",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="API key (default reads OPENAI_API_KEY or DEEPSEEK_API_KEY).",
    )
    parser.add_argument("--max_tokens", type=int, default=None, help="Max tokens per completion.")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of problems for a quick run.",
    )
    parser.add_argument(
        "--skip",
        type=int,
        default=0,
        help="Skip first N problems (useful for resuming).",
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append to output file instead of overwriting.",
    )
    return parser.parse_args()


def ensure_dir(path: str) -> None:
    d = os.path.dirname(os.path.abspath(path))
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)


def main():
    args = parse_args()
    items = load_aime_dataset(os.path.abspath(args.dataset))
    
    # Apply skip and limit
    if args.skip > 0:
        items = items[args.skip :]
    if args.limit is not None:
        items = items[: args.limit]

    client = LLMClient(model=args.model, api_key=args.api_key, base_url=args.api_base)
    agent = AIMEAgent(client)

    ensure_dir(args.output)
    total_tasks = len(items) * args.rollouts
    completed = 0
    
    print(f"开始运行: {len(items)} 个问题 × {args.rollouts} 次rollout = {total_tasks} 个任务")
    if args.skip > 0:
        print(f"跳过前 {args.skip} 个问题")
    print(f"模式: {args.mode}")
    print(f"输出文件: {args.output} ({'追加' if args.append else '覆盖'})")
    print("-" * 60)
    
    file_mode = "a" if args.append else "w"
    with open(args.output, file_mode, encoding="utf-8") as out_f:
        for idx, item in enumerate(items, 1):
            pid = item["id"]
            problem = item["problem"]
            gold = item.get("gold_answer", "")
            
            print(f"\n[问题 {idx}/{len(items)}] ID={pid}")
            print(f"问题: {problem[:100]}..." if len(problem) > 100 else f"问题: {problem}")

            for rid in range(args.rollouts):
                completed += 1
                print(f"  Rollout {rid+1}/{args.rollouts} - ", end="", flush=True)
                
                try:
                    if args.mode == "baseline":
                        response = agent.solve_without_tool(
                            problem, temperature=args.temperature, max_tokens=args.max_tokens
                        )
                    else:
                        response = agent.solve_with_tool(
                            problem,
                            temperature=args.temperature,
                            max_steps=args.max_steps,
                            max_tokens=args.max_tokens,
                        )
                    print(f"✓ 完成 ({completed}/{total_tasks})")

                    record: Dict[str, Any] = {
                        "id": pid,
                        "rollout_id": rid,
                        "problem": problem,
                        "answer": gold,  # gold for evaluator
                        "llm_response": response,
                        "mode": args.mode,
                        "temperature": args.temperature,
                        "model": args.model,
                    }
                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out_f.flush()  # 立即写入文件
                    
                except Exception as e:
                    print(f"✗ 失败: {e}")
                    # 仍然写入错误记录
                    record: Dict[str, Any] = {
                        "id": pid,
                        "rollout_id": rid,
                        "problem": problem,
                        "answer": gold,
                        "llm_response": f"ERROR: {str(e)}",
                        "mode": args.mode,
                        "temperature": args.temperature,
                        "model": args.model,
                    }
                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out_f.flush()

    print("\n" + "=" * 60)
    print(f"✓ 完成！已将预测结果写入: {args.output}")
    print(f"总计完成: {completed}/{total_tasks} 个任务")
    print("\n下一步，运行评估脚本:")
    print(f"python scripts/evaluate_aime.py --input {args.output} --output {args.output.replace('.jsonl', '_eval.jsonl')}")
    print("=" * 60)


if __name__ == "__main__":
    main()


