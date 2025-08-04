import google.generativeai as genai
import os
from dotenv import load_dotenv
import datetime
import time
import requests
import json

# Load the API keys from the .env file
load_dotenv()

# --- Explicitly check for all API keys and exit if not found ---
gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    print("Error: GEMINI_API_KEY not found. Please add your Gemini API key to the .env file.")
    exit()

weatherapi_key = os.getenv("WEATHERAPI_KEY")
if not weatherapi_key:
    print("Error: WEATHERAPI_KEY not found. Please add your WeatherAPI key to the .env file.")
    exit()

# Configure the Gemini API with the verified key
genai.configure(api_key=gemini_api_key)

# Define a function that will be our first tool
def get_current_time():
    """
    Returns the current time in a human-readable format.
    """
    now = datetime.datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S")

# NEW: Define a function to get weather by city name using WeatherAPI.com
def get_current_weather(city: str):
    """
    Returns the current weather for a given city using WeatherAPI.com.
    Args:
        city: The name of the city to get the weather for.
    """
    api_key = os.getenv("WEATHERAPI_KEY")
    base_url = "http://api.weatherapi.com/v1/current.json"
    complete_url = f"{base_url}?key={api_key}&q={city}"

    try:
        response = requests.get(complete_url)
        response.raise_for_status()

        data = response.json()
        
        # Check if the city was found and a valid response was received
        if "error" not in data:
            location_data = data['location']
            current_data = data['current']
            
            temperature = f"{current_data['temp_c']}°C"
            condition = current_data['condition']['text']
            
            return {"temperature": temperature, "condition": condition}
        else:
            return {"error": data['error']['message']}

    except requests.exceptions.RequestException as e:
        return {"error": f"Failed to connect to the weather service: {e}"}
    except Exception as e:
        return {"error": f"An error occurred: {e}"}


# Manual tool definitions for compatibility
time_tool_declaration = genai.protos.FunctionDeclaration(
    name='get_current_time',
    description='Returns the current time in a human-readable format.',
    parameters=genai.protos.Schema(
        type=genai.protos.Type.OBJECT,
        properties={},
    )
)

# NEW: Define the weather tool with the simplified parameters for WeatherAPI.com
weather_tool_declaration = genai.protos.FunctionDeclaration(
    name='get_current_weather',
    description='Returns the current weather for a specified city.',
    parameters=genai.protos.Schema(
        type=genai.protos.Type.OBJECT,
        properties={
            'city': genai.protos.Schema(
                type=genai.protos.Type.STRING,
                description='The name of the city to get the weather for.'
            )
        },
        required=['city'],
    )
)

# Create a GenerativeModel instance with the system instruction and BOTH tools
model = genai.GenerativeModel(
    'gemini-2.5-flash',
    system_instruction="""From now on, you are a friendly expert in Python programming. You answer my questions about code, best practices, and debugging. Keep your answers clear and concise. Do NOT answer questions that are not related to Python programming.
    
    You have access to a tool to get the current time and a tool to get the weather for a specific location.""",
    tools=[time_tool_declaration, weather_tool_declaration]
)

# Start a new chat session.
chat = model.start_chat()

def get_gemini_response_with_memory(prompt):
    MAX_RETRIES = 5
    retry_count = 0
    delay = 1 # Start with a 1-second delay

    while retry_count < MAX_RETRIES:
        try:
            response = chat.send_message(prompt)

            # Loop to handle a chain of function calls
            while True:
                tool_responses = []
                response_text = ""
                
                # Iterate through all parts of the response
                if response.candidates and response.candidates[0].content:
                    for part in response.candidates[0].content.parts:
                        if part.function_call:
                            tool_call = part.function_call
                            tool_name = tool_call.name
                            tool_args = tool_call.args
                            
                            if tool_name == 'get_current_time':
                                tool_output = get_current_time()
                                response_data = {'time': tool_output}
                            elif tool_name == 'get_current_weather':
                                tool_output = get_current_weather(**tool_args)
                                response_data = tool_output
                            else:
                                response_data = {"error": "Unknown tool."}

                            tool_responses.append(
                                genai.protos.Part(
                                    function_response=genai.protos.FunctionResponse(
                                        name=tool_name,
                                        response=response_data,
                                    )
                                )
                            )
                        elif part.text:
                            response_text += part.text
                
                # If we have a text response, return it and break the inner loop
                if response_text:
                    return response_text
                
                # If we have tool responses, send them back and continue the inner loop
                if tool_responses:
                    response = chat.send_message(
                        genai.protos.Content(
                            parts=tool_responses
                        )
                    )
                else:
                    # If no text or tool calls were found, something is wrong.
                    return "No text content was returned. This may be due to safety filters or an unexpected model response."
    
        except genai.types.BlockedPromptException as e:
            # Handle cases where the prompt is blocked by safety filters
            return f"An error occurred: The prompt was blocked due to safety concerns: {e}"

        except Exception as e:
            # This is where we catch the 429 error and other exceptions
            print(f"An error occurred on attempt {retry_count + 1}: {e}")
            if "429" in str(e) and retry_count < MAX_RETRIES -1:
                print(f"Retrying in {delay} seconds...")
                time.sleep(delay)
                delay *= 2  # Exponentially increase the delay
                retry_count += 1
            else:
                return f"An error occurred after multiple retries: {e}"
    
    return "An error occurred after multiple retries. The API call could not be completed."

# Main chat loop
def chat_loop():
    print("Gemini Agent is ready. Type 'exit' to quit.")
    while True:
        user_input = input("You: ")
        if not user_input.strip():
            continue
        if user_input.lower() == 'exit':
            print("Goodbye!")
            break
        
        ai_response = get_gemini_response_with_memory(user_input)
        
        print(f"Agent: {ai_response}")

if __name__ == "__main__":
    chat_loop()