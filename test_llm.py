import ollama

response = ollama.chat(
    model="gemma3:4b",
    messages=[
        {"role": "user", "content": "Say hello in one sentence"}
    ]
)

print(response['message']['content'])