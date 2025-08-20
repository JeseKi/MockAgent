import json
import random
import string
import time
import uuid
import argparse
import re
import sys
import asyncio
from typing import Union

from scheams import LLMOutputDelta, ChoiceDelta, LLMOutputChunk, StreamEvent, ToolCall, ToolResult, Function, Usage

class MockAgent:
    """
    一个模拟的 Agent 类，用于模拟带有工具调用功能的流式语言模型。
    它以统一、类型安全的 StreamEvent 结构进行流式输出。
    """

    def __init__(self, max_length: int = 200, num_rounds: int = 3, sleep_time: float = 0.1):
        if max_length <= 0 or num_rounds <= 0:
            raise ValueError("max_length 和 num_rounds 必须是正整数。")
        self.max_length = max_length
        self.num_rounds = num_rounds
        self.sleep_time = sleep_time
        
    def _generate_random_string(self, length: int, chars: str = string.ascii_letters + string.digits + " ") -> str:
        return ''.join(random.choice(chars) for _ in range(length))

    def _generate_random_value(self) -> Union[str, int, float]:
        rand_type = random.choice(['str', 'int', 'float'])
        if rand_type == 'str':
            return self._generate_random_string(random.randint(5, 10), string.ascii_letters)
        elif rand_type == 'int':
            return random.randint(1, 1000)
        else:
            return round(random.uniform(1.0, 1000.0), 2)

    def _stream_text_chunks(self, chat_id: str, model_name: str, created_time: int, field_name: str, span_wrapper: bool = False):
        full_text = ""
        
        if span_wrapper:
            yield '<span data-type="text">'

        while True:
            stop_prob = (len(full_text) / self.max_length) ** 2
            if random.random() < stop_prob and len(full_text) > 50:
                break
            
            remaining_len = self.max_length - len(full_text)
            chunk_size = random.randint(5, max(6, min(20, remaining_len)))
            chunk_text = self._generate_random_string(chunk_size) + " "
            
            if len(full_text) + len(chunk_text) > self.max_length:
                break
                
            full_text += chunk_text
            yield chunk_text
            time.sleep(self.sleep_time)

        if span_wrapper:
            yield '</span>'
        
        return full_text

    async def stream(self):
        """
        主要的生成器方法，用于按顺序产生统一的 StreamEvent 事件流。
        """
        for i in range(self.num_rounds):
            is_last_round = (i == self.num_rounds - 1)
            chat_id = f"chatcmpl-{self._generate_random_string(29)}"
            model_name = "mock-agent-pro-v3"
            created_time = int(time.time())
            tool_call_id = f"call_{self._generate_random_string(24)}"
            event_id = f"evt_{uuid.uuid4()}"

            # --- LLM 输出阶段 ---
            
            # 1. 流式输出 'reasoning_content'
            full_reasoning = ""
            for chunk in self._stream_text_chunks(chat_id, model_name, created_time, 'reasoning_content', span_wrapper=True):
                full_reasoning += chunk
                delta = LLMOutputDelta(reasoning_content=chunk)
                choice = ChoiceDelta(delta=delta)
                llm_chunk = LLMOutputChunk(id=chat_id, choices=[choice], created=created_time, model=model_name)
                event = StreamEvent(id=event_id, role="assistant", llm_output=llm_chunk)
                yield f"data: {event.model_dump_json(by_alias=True)}\n\n"

            # 2. 流式输出 'content'
            full_content = ""
            for chunk in self._stream_text_chunks(chat_id, model_name, created_time, 'content'):
                full_content += chunk
                delta = LLMOutputDelta(content=chunk)
                choice = ChoiceDelta(delta=delta)
                llm_chunk = LLMOutputChunk(id=chat_id, choices=[choice], created=created_time, model=model_name)
                event = StreamEvent(id=event_id, role="assistant", llm_output=llm_chunk)
                yield f"data: {event.model_dump_json(by_alias=True)}\n\n"

            # 3. 构建并 yield 最终的 LLM 块 (包含 tool_calls 或 stop)
            final_delta = LLMOutputDelta()
            if not is_last_round:
                tool_call = ToolCall(
                    id=tool_call_id,
                    function=Function(
                        name=self._generate_random_string(10, string.ascii_lowercase),
                        arguments=json.dumps({
                            "name": self._generate_random_string(8, string.ascii_lowercase),
                            "arg1": self._generate_random_value(),
                            "arg2": self._generate_random_value(),
                        }, ensure_ascii=False)
                    )
                )
                final_delta.tool_calls = [tool_call]

            final_choice = ChoiceDelta(
                delta=final_delta,
                finish_reason="stop" if is_last_round else "tool_calls"
            )
            final_llm_chunk = LLMOutputChunk(
                id=chat_id, choices=[final_choice], created=created_time, model=model_name,
                usage=Usage(
                    prompt_tokens=random.randint(50, 150),
                    completion_tokens=len(full_reasoning) + len(full_content),
                    total_tokens=random.randint(50, 150) + len(full_reasoning) + len(full_content)
                )
            )
            final_event = StreamEvent(id=event_id, role="assistant", llm_output=final_llm_chunk)
            yield f"data: {final_event.model_dump_json(by_alias=True)}\n\n"
            time.sleep(self.sleep_time)
            
            # --- Tool Result 阶段 ---
            if not is_last_round:
                tool_res = ToolResult(
                    tool_call_id=tool_call_id,
                    content=self._generate_random_string(30)
                )
                tool_event = StreamEvent(id=event_id, role="tool", tool_result=tool_res)
                yield f"data: {tool_event.model_dump_json(by_alias=True)}\n\n"
                time.sleep(self.sleep_time)

        yield "data: [DONE]\n\n"

async def run_agent_cli(args):
    """
    运行 Agent 的 CLI，并以用户友好的、真正流式的方式打印输出。
    """
    mock_agent = MockAgent(max_length=args.max_length, num_rounds=args.num_rounds)
    
    print("--- 开始模拟 Agent 数据流 ---\n")

    # 用于控制标题只打印一次的状态标志
    is_reasoning_started = False
    is_content_started = False

    async for event_str in mock_agent.stream():
        if args.verbose:
            print(f"\033[90m{event_str.strip()}\033[0m")

        if not event_str.startswith("data:"):
            continue
        
        data_str = event_str[5:].strip()
        if data_str == "[DONE]":
            print("\n\n--- 模拟 Agent 数据流结束 ---")
            break

        try:
            data = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        
        try:
            event = StreamEvent.model_validate(data)
        except Exception:
            continue

        if event.role == "tool" and event.tool_result:
            print(f"\n\033[1;33m[工具结果]\033[0m ID: {event.tool_result.tool_call_id}")
            print(f"  \033[33m↪ {event.tool_result.content}\033[0m\n")
            # 为下一轮重置状态
            is_reasoning_started = False
            is_content_started = False
            continue

        if event.role == "assistant" and event.llm_output:
            choice = event.llm_output.choices[0]
            delta = choice.delta

            if delta.reasoning_content:
                if not is_reasoning_started:
                    sys.stdout.write("\033[1;34m[LLM 思考]\033[0m\n")
                    is_reasoning_started = True
                
                cleaned_chunk = re.sub('<[^<]+?>', '', delta.reasoning_content)
                sys.stdout.write(cleaned_chunk)
                sys.stdout.flush()
            
            if delta.content:
                if not is_content_started:
                    # 如果前面有思考内容，先换行
                    if is_reasoning_started:
                        sys.stdout.write('\n')
                    sys.stdout.write("\n\033[1;32m[LLM 输出]\033[0m\n")
                    is_content_started = True

                sys.stdout.write(delta.content)
                sys.stdout.flush()

            if choice.finish_reason:
                sys.stdout.write('\n') # 结束当前行
                if choice.finish_reason == "tool_calls" and delta.tool_calls:
                    tool_call = delta.tool_calls[0]
                    func = tool_call.function
                    print(f"\n\033[1;35m[工具调用]\033[0m \n  函数: {func.name}\n  参数: {func.arguments}")
                
                print() # 在一轮结束后增加额外的空行

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="运行一个模拟的流式 Agent。")
    parser.add_argument("--max-length", type=int, default=150, help="每轮生成文本的最大长度。")
    parser.add_argument("--num-rounds", type=int, default=2, help="Agent 执行的“思考->工具->结果”的总轮数。")
    parser.add_argument("-v", "--verbose", action="store_true", help="启用此选项后，会额外输出原始的 JSON 数据块。")
    
    try:
        import pydantic # noqa: F401
    except ImportError:
        print("错误: Pydantic 未安装。请运行 'pip install pydantic' 来安装它。")
        exit(1)

    args = parser.parse_args()
    asyncio.run(run_agent_cli(args))
