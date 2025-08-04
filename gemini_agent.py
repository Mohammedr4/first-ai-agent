import google.generativeai as genai
import os
from dotenv import load_dotenv

# Load the API key from the .env file
load_dotenv()
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# Create a GenerativeModel instance
model = genai.GenerativeModel('gemini-2.5-flash')

# 1. Start a new chat session. This object will manage the conversation history.
chat = model.start_chat()

# This function sends a message to the chat session and gets a response
def get_gemini_response_with_memory(prompt):
    try:
        # Use the chat.send_message method for multi-turn conversations
        response = chat.send_message(prompt)
        
        # Add a check for a valid response object
        if response and hasattr(response, 'text'):
            return response.text
        else:
            # If no text is returned, this might be a safety filter block
            # Let's check for an error message or provide a default response
            if response and hasattr(response, 'prompt_feedback') and response.prompt_feedback:
                return f"An error occurred with your prompt: {response.prompt_feedback.safety_ratings}"
            return "No text content was returned. This may be due to safety filters or an invalid response."
    except Exception as e:
        return f"An error occurred: {e}"

# Main chat loop
def chat_loop():
    print("Gemini Agent is ready. Type 'exit' to quit.")
    while True:
        user_input = input("You: ")
        if user_input.lower() == 'exit':
            print("Goodbye!")
            break
        
        # Get the response from Gemini using the new function
        ai_response = get_gemini_response_with_memory(user_input)
        
        # Print the AI's response
        print(f"Agent: {ai_response}")

# Start the agent
if __name__ == "__main__":
    chat_loop()