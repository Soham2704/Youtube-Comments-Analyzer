import os
import google.generativeai as genai
from dotenv import load_dotenv
from googleapiclient.discovery import build
from urllib.parse import urlparse, parse_qs
from textblob import TextBlob

def get_video_id(url):
    """Extracts the YouTube video ID from a URL."""
    query = urlparse(url)
    if query.hostname == 'youtu.be':
        return query.path[1:]
    if query.hostname in ('www.youtube.com', 'youtube.com'):
        if query.path == '/watch':
            p = parse_qs(query.query)
            return p.get('v', [None])[0]
        if query.path.startswith(('/embed/', '/v/')):
            return query.path.split('/')[2]
    return None

def get_comment_sentiment(comment):
    """Analyzes the sentiment of a comment."""
    analysis = TextBlob(comment)
    if analysis.sentiment.polarity > 0.05:
        return 'Positive'
    elif analysis.sentiment.polarity < -0.05:
        return 'Negative'
    else:
        return 'Neutral'

# Load environment variables from .env file
load_dotenv()

# --- CONFIGURATION ---
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
YOUTUBE_URL = "https://www.youtube.com/watch?v=CrdDKEs28cw" 
# This is the question you want to ask the AI about the comments
QUESTION = "Based on these comments, what is the main feedback for the creator?"
# --- END CONFIGURATION ---

video_id = get_video_id(YOUTUBE_URL)
all_comments = []

if not YOUTUBE_API_KEY or not GEMINI_API_KEY:
    print("Error: API keys not found. Make sure your .env file has YOUTUBE_API_KEY and GEMINI_API_KEY.")
elif not video_id:
    print(f"Error: Could not extract a valid Video ID from the URL: {YOUTUBE_URL}")
else:
    try:
        # STEP 1: DATA COLLECTION
        youtube = build('youtube', 'v3', developerKey=YOUTUBE_API_KEY)
        request = youtube.commentThreads().list(part="snippet", videoId=video_id, maxResults=100)
        
        print("Fetching comments...")
        while request:
            response = request.execute()
            for item in response.get('items', []):
                comment = item['snippet']['topLevelComment']['snippet']['textOriginal']
                all_comments.append(comment)
            request = youtube.commentThreads().list_next(previous_request=request, previous_response=response)
        
        print(f"\n--- FETCHED {len(all_comments)} TOTAL COMMENTS ---\n")

        # STEP 2: SENTIMENT ANALYSIS
        sentiment_counts = {'Positive': 0, 'Negative': 0, 'Neutral': 0}
        for comment in all_comments:
            sentiment = get_comment_sentiment(comment)
            sentiment_counts[sentiment] += 1

        print("--- SENTIMENT SUMMARY ---")
        print(f"Positive: {sentiment_counts['Positive']}, Negative: {sentiment_counts['Negative']}, Neutral: {sentiment_counts['Neutral']}\n")

        # STEP 3: GENERATIVE Q&A
        if all_comments:
            print("--- GENERATIVE SUMMARY FROM GEMINI ---")
            
            # Configure the Gemini client
            genai.configure(api_key=GEMINI_API_KEY)
            model = genai.GenerativeModel('models/gemini-2.5-pro-preview-03-25')
            
            # Combine all comments into a single block of text
            comments_text = "\n".join(all_comments)
            
            # Create the prompt for the model
            prompt = f"{QUESTION}\n\nHere are the comments:\n---\n{comments_text}"
            
            # Get the response from the model
            ai_response = model.generate_content(prompt)
            print(ai_response.text)

    except Exception as e:
        print(f"\n--- AN ERROR OCCURRED ---")
        print(f"Error details: {e}")
