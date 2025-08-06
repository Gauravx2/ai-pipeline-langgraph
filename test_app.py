import os
import pytest
from unittest.mock import patch, MagicMock
import app

# --- LangSmith LLM Evaluation Utility ---
def evaluate_llm_response(prompt, response):
    """
    Log/evaluate LLM response using LangSmith tracing (mocked for test).
    """
    # In real usage, you would use LangSmith's SDK or API here.
    # For test, just assert response is not empty and log.
    assert response, "LLM response is empty!"
    print(f"[LangSmith Eval] Prompt: {prompt}\nResponse: {response}")

# --- API Handling Tests ---
def test_get_weather_success():
    with patch('app.OWM') as mock_owm:
        mock_mgr = MagicMock()
        mock_weather = MagicMock()
        mock_weather.detailed_status = 'clear sky'
        mock_weather.temperature.return_value = {'temp': 25}
        mock_observation = MagicMock()
        mock_observation.weather = mock_weather
        mock_mgr.weather_at_place.return_value = mock_observation
        mock_owm.return_value.weather_manager.return_value = mock_mgr
        
        result = app.get_weather('London')
        assert 'London' in result and 'clear sky' in result

def test_get_weather_no_api_key():
    with patch('app.OPENWEATHERMAP_API_KEY', None):
        result = app.get_weather('London')
        assert 'API key not set' in result

# --- Retrieval Logic Tests ---
def test_get_info_from_pdf_no_file():
    with patch('os.path.exists', return_value=False):
        result = app.get_info_from_pdf('test')
        assert 'PDF file not found' in result

def test_get_info_from_pdf_success():
    with patch('os.path.exists', return_value=True), \
         patch('app.get_retriever') as mock_get_retriever:
        mock_retriever = MagicMock()
        mock_doc = MagicMock()
        mock_doc.page_content = 'Relevant PDF content.'
        mock_retriever.get_relevant_documents.return_value = [mock_doc]
        mock_get_retriever.return_value = mock_retriever
        result = app.get_info_from_pdf('test')
        assert 'Relevant PDF content.' in result

def test_get_info_from_pdf_empty():
    with patch('os.path.exists', return_value=True), \
         patch('app.get_retriever') as mock_get_retriever:
        mock_retriever = MagicMock()
        mock_retriever.get_relevant_documents.return_value = []
        mock_get_retriever.return_value = mock_retriever
        result = app.get_info_from_pdf('test')
        assert "couldn't find any content" in result or "empty" in result

# --- LLM Processing Tests ---
def test_call_model_invokes_llm():
    state = {'messages': ['test message']}
    with patch('app.ChatOpenAI') as mock_llm:
        mock_instance = MagicMock()
        mock_instance.bind_tools.return_value = mock_instance
        mock_instance.invoke.return_value = MagicMock()
        mock_llm.return_value = mock_instance
        result = app.call_model(state)
        assert 'messages' in result

def test_should_continue_end():
    msg = MagicMock()
    msg.tool_calls = []
    state = {'messages': [msg]}
    assert app.should_continue(state) == 'end'

def test_should_continue_continue():
    msg = MagicMock()
    msg.tool_calls = ['something']
    state = {'messages': [msg]}
    assert app.should_continue(state) == 'continue'

# --- LangSmith LLM Evaluation Example ---
def test_langsmith_eval():
    prompt = "What is the weather in Paris?"
    response = "The weather in Paris is sunny."
    evaluate_llm_response(prompt, response)
