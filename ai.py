# ai.py

import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor, Tool
from langchain.chains import LLMMathChain
from typing import Optional

load_dotenv()

# --- LLM Definition ---
llm = ChatOpenAI(
    model="gpt-4o-mini", 
    temperature=0, 
    api_key=os.getenv("OPENAI_API_KEY")
)


# --- Helper Function ---
def dict_to_string(obj, level=0):
    strings = []
    indent = "  " * level
    
    if isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(value, (dict, list)):
                nested_string = dict_to_string(value, level + 1)
                strings.append(f"{indent}{key}: {nested_string}")
            else:
                strings.append(f"{indent}{key}: {value}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            nested_string = dict_to_string(item, level + 1)
            strings.append(f"{indent}Item {idx + 1}: {nested_string}")
    else:
        strings.append(f"{indent}{obj}")

    return ", ".join(strings)


# --- 1. Macro Calculator Flow ---
def get_macros(profile: dict, goals: list) -> dict:
    prompt_str = """
    Based on the following user profile, please calculate the recommended daily intake of protein (in grams), calories, fat (in grams), and carbohydrates (in grams) to achieve their goals.
    Ensure that the response is in JSON format with no additional explanations or text.
    
    User Profile: {profile}
    Goals: {goals}

    Output Format:
    Return the result in JSON format only, with the keys: "protein", "calories", "fat", and "carbs".
    Each key should have a numerical value. Do not include any additional text or explanations, only the JSON object.
    
    Notes:
    Ensure you do not include ```json ``` in the response, simply give me a valid json string with no formatting or display options
    """
    
    prompt = ChatPromptTemplate.from_template(prompt_str)
    parser = JsonOutputParser()
    macro_chain = prompt | llm | parser
    
    profile_str = dict_to_string(profile)
    goals_str = ", ".join(goals)
    
    print("Requesting macros from LangChain...")
    result = macro_chain.invoke({
        "profile": profile_str,
        "goals": goals_str
    })
    
    return result


# --- 2. Ask AI (Router) Flow ---

def _get_router_chain():
    router_template = """You are a decision-making assistant, and your task is to respond with either "Yes" or "No" only—nothing else.

Here is the input: {question}

If the user is requesting anything that involves math, respond with "Yes."
If the user is asking a general question or making a request that does not involve math, respond with "No."
Your responses should be limited to "Yes" or "No" without any additional details or explanations."""
    
    prompt = ChatPromptTemplate.from_template(router_template)
    return prompt | llm | StrOutputParser()

def _get_general_chain():
    general_template = """You are a highly experienced personal trainer and dietitian, an expert in health, nutrition, and fitness.
You have access to detailed profile information about the user, including their nutritional habits and biometric statistics.
Use the following user profile context to provide a personalized and accurate response.

Profile: {profile}
User Question:
"{user_question}"
Notes/Facts: {notes}"""
    
    prompt = ChatPromptTemplate.from_template(general_template)
    return prompt | llm | StrOutputParser()

def _get_math_agent():
    """
    Creates the "True" branch: the math agent.
    This now uses the LLMMathChain as you correctly specified.
    """
    
    # 1. Create the LLMMathChain for calculations
    problem_chain = LLMMathChain.from_llm(llm=llm)
    
    # 2. Wrap the chain in a Tool object
    math_tool = Tool.from_function(
        name="Calculator",
        func=problem_chain.run,
        description="Useful for when you need to answer questions about math. This tool is only for math questions and nothing else. Only input mathematical expressions.",
    )
    
    # 3. Create the list of tools
    tools = [math_tool]
    
    # 4. Create the agent prompt
    agent_prompt_str = """You are a helpful assistant that can uses the tools provided to answer questions.
You have access to a users profile and notes which you can use to assist in your answer.
The users profile is:
{profile}

Notes/facts are: {notes}"""
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", agent_prompt_str),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"), 
    ])
    
    # 5. Create the agent and executor
    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True)

# --- This is the main function our Streamlit app will call ---
def ask_ai(profile: dict, notes: list, question: str) -> str:
    """
    Replicates the 'AskAIV2.json' router flow using LangChain.
    """
    
    profile_str = dict_to_string(profile)
    notes_str = "\n".join([note.get("text", "") for note in notes])

    router_chain = _get_router_chain()
    print(f"Routing question: {question}")
    classification = router_chain.invoke({"question": question})
    print(f"Router result: {classification}")

    if "yes" in classification.lower():
        print("Running Math Agent...")
        agent_executor = _get_math_agent()
        
        # We wrap this in a try...except block because LLMMathChain
        # can sometimes fail if the LLM doesn't output a perfect expression.
        try:
            result = agent_executor.invoke({
                "input": question,
                "profile": profile_str,
                "notes": notes_str
            })
            return result["output"]
        except Exception as e:
            print(f"Error in Math Agent: {e}")
            return "I had trouble with that calculation. Could you try rephrasing it as a simple math problem?"
        
    else:
        print("Running General Advice Chain...")
        general_chain = _get_general_chain()
        result = general_chain.invoke({
            "user_question": question,
            "profile": profile_str,
            "notes": notes_str
        })
        return result