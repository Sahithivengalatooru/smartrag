import os
from dotenv import load_dotenv

load_dotenv()
HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACEHUB_API_TOKEN")

# Now use the token as needed in your Hugging Face calls
print(f"Using Hugging Face token: {HUGGINGFACE_TOKEN[:10]}...")  # just for test




