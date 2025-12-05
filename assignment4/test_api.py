#!/usr/bin/env python3
"""简单的API连接测试脚本"""
import os
import sys

# 添加src到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from llm_client import LLMClient

def test_api_connection():
    """测试API连接是否正常"""
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        print("❌ 错误: 未设置 DEEPSEEK_API_KEY")
        print("请运行: export DEEPSEEK_API_KEY='your_key_here'")
        return False
    
    print(f"✓ API Key 已设置: {api_key[:10]}...")
    
    try:
        print("\n正在测试API连接...")
        client = LLMClient(model="deepseek-chat", api_key=api_key, timeout=30.0)
        
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Say 'Hello' in one word."}
        ]
        
        print("发送测试请求...")
        response = client.chat(messages=messages, temperature=0.6, max_tokens=50)
        
        content = response["choices"][0]["message"].get("content", "")
        print(f"\n✓ API 连接成功!")
        print(f"响应: {content}")
        return True
        
    except Exception as e:
        print(f"\n❌ API 连接失败: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_api_connection()
    sys.exit(0 if success else 1)

