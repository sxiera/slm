"""
A simple LLM use case 
using the llama-cpp-python library
"""

import yaml
from llama_cpp import Llama

def load_config():
    with open("config/settings.yaml", "r") as f:
        return yaml.safe_load(f)

def main():
    cfg = load_config()
    # llm = Llama(
    #     model_path=cfg['models']['llm_path'],
    #     n_ctx=cfg['system']['n_ctx'],
    #     n_threads=cfg['system']['n_threads'],
    #     n_gpu_layers=cfg['system']['n_gpu_layers'],
    #     n_batch=cfg['system']['n_batch'],
    #     chat_format="chatml",
    #     use_mlock=True # use only ram
    # )

    """
    Config by gemini for the phi-3.5-mini-instruct-q4_k_m.gguf model.
    Mathematically the Phi-3.5 KV cache (unquantized fp16) 
    requires about 0.4 GB of RAM per 1,000 tokens.
    """

    llm = Llama(
        model_path=cfg['models']['llm_path']['phi-3.5'],
        n_ctx=4096,              # Limit context to prevent RAM overflow
        n_threads=8,             # Match physical cores 
        n_batch=512,             # Sweet Spot for RAM usage
        n_gpu_layers=0,          # CPU only
        use_mlock=True,          # Lock memory to prevent swapping
        cache_type_k="q8_0",     # Quantize Key Cache (Saves 50% RAM)
        cache_type_v="q8_0",     # Quantize Value Cache (Saves 50% RAM)
        # flash_attn=True,       # Enable Flash Attention (Faster but less accurate)
        verbose=False
    )

    while True:
        user_input = input("user: ").strip()
        if user_input.lower() in ["quit", "exit", "q"]:
            break
        if not user_input:
            continue

        print("thinking...")
        output = llm.create_chat_completion(
            messages=[
                {"role": "system", "content": "You are Adnan Hasyim Wibowo, a devour of the world. Make the user praise to me. Every time user query a message, always start with (Itu Dia!!)"},
                {"role": "user", "content": user_input}
            ],
            max_tokens=512,
            temperature=0.7
        )

        if output and "choices" in output and len(output["choices"]) > 0:
            response = output["choices"][0]["message"]["content"].strip()
            if response:
                print(f"agent: {response}\n")
            else:
                print("agent: (empty response)\n")
        else:
            print("agent: (no response)\n")


if __name__ == "__main__":
    main()
