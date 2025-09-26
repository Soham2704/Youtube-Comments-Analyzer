# YouTube Comment Analyzer 🚀

This is a web application built with Streamlit that analyzes comments from any YouTube video.

## Features
- Fetches all comments from a given video URL.
- Performs high-accuracy sentiment analysis using the Gemini API.
- Displays an interactive pie chart of the sentiment breakdown.
- Provides a general AI-generated summary of the comments.
- Allows users to ask their own specific questions about the comments.

## How to Run
1.  Clone the repository.
2.  Create a `.env` file with your `YOUTUBE_API_KEY` and `GEMINI_API_KEY`.
3.  Install the required packages: `pip install -r requirements.txt`
4.  Run the app: `streamlit run app.py`