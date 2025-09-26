import os
import streamlit as st
import google.generativeai as genai
from dotenv import load_dotenv
from googleapiclient.discovery import build
from urllib.parse import urlparse, parse_qs
import plotly.express as px
import concurrent.futures # For concurrent analysis

# --- HELPER FUNCTIONS ---
def load_css(file_name):
    """Loads a CSS file and injects it into the Streamlit app."""
    with open(file_name) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
        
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

def analyze_comment_batch(batch):
    """Analyzes a single batch of comments and returns a list of sentiments."""
    # Each thread needs its own model instance for stability
    model = genai.GenerativeModel('models/gemini-2.5-pro-preview-05-06') 
    
    numbered_comments = "\n".join([f"{idx+1}. {c}" for idx, c in enumerate(batch)])
    prompt = f"""
        You are an expert sentiment analyst for YouTube comments.
        Analyze the sentiment for each comment in the following numbered list.
        - Respond with a numbered list of the same size.
        - Each item in the list must be ONLY one word: 'Positive', 'Negative', or 'Neutral'.
        - 'Positive' means the user is happy, thankful, or excited.
        - 'Negative' means the user is critical, unhappy, or complaining.
        - 'Neutral' means the user is asking a question or making a factual statement.

        Here are some examples:
        - Comment: "Wow, this is amazing! 🤩 Thank you so much!"
        - Sentiment: Positive
        - Comment: "The audio is a bit quiet, I had trouble hearing."
        - Sentiment: Negative
        - Comment: "What software did you use to edit this?"
        - Sentiment: Neutral

        Now, analyze the following comments:

        COMMENTS:
        {numbered_comments}
        """
    
    response = model.generate_content(prompt)
    return response.text.strip().split('\n')

# --- LOAD API KEYS ---
load_dotenv()
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not YOUTUBE_API_KEY or not GEMINI_API_KEY:
    st.error("API Keys not found. Please ensure YOUTUBE_API_KEY and GEMINI_API_KEY are set in your .env file.")
    st.stop() # Stop the app if keys are missing

genai.configure(api_key=GEMINI_API_KEY)


# --- SESSION STATE INITIALIZATION ---
if 'analysis_complete' not in st.session_state:
    st.session_state.analysis_complete = False
    st.session_state.all_comments = []
    st.session_state.positive_comments = []
    st.session_state.negative_comments = []
    st.session_state.neutral_comments = []
    st.session_state.summary = ""

# --- STREAMLIT APP LAYOUT ---
st.set_page_config(layout="wide")
load_css("styles.css") # This line loads the stylesheet

# Create a centered "hero" section for the title
with st.container():
    col1, col2, col3 = st.columns([1, 3, 1]) # Use columns to create whitespace on sides
    with col2:
        st.title("YouTube Comment Analyzer 🚀")
        st.markdown("Enter a YouTube video URL to get sentiment analysis and AI-driven insights from its comments.")

st.divider() # Add a visual separator

youtube_url = st.text_input("YouTube Video URL", placeholder="e.g., https://www.youtube.com/watch?v=dQw4w9WgXcQ", label_visibility="collapsed")

if st.button("Analyze Comments"):
    if youtube_url:
        video_id = get_video_id(youtube_url)
        if video_id:
            with st.spinner("Fetching and analyzing all comments... This may take a moment."):
                try:
                    # STEP 1: Fetch Comments
                    youtube = build('youtube', 'v3', developerKey=YOUTUBE_API_KEY)
                    request = youtube.commentThreads().list(part="snippet", videoId=video_id, maxResults=100)
                    st.session_state.all_comments = []
                    while request:
                        response = request.execute()
                        for item in response.get('items', []):
                            st.session_state.all_comments.append(item['snippet']['topLevelComment']['snippet']['textOriginal'])
                        request = youtube.commentThreads().list_next(previous_request=request, previous_response=response)
                    
                    if st.session_state.all_comments:
                        # STEP 2: Analyze Sentiment (Concurrent)
                        st.write("Analyzing sentiment concurrently...")
                        
                        batch_size = 25
                        comment_batches = [st.session_state.all_comments[i:i + batch_size] for i in range(0, len(st.session_state.all_comments), batch_size)]
                        
                        all_sentiments = []
                        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
                            future_to_batch = {executor.submit(analyze_comment_batch, batch): batch for batch in comment_batches}
                            
                            progress_bar = st.progress(0, text="Analyzing...")
                            processed_batches = 0
                            for future in concurrent.futures.as_completed(future_to_batch):
                                all_sentiments.extend(future.result())
                                processed_batches += 1
                                progress_bar.progress(processed_batches / len(comment_batches), text=f"Analyzed batch {processed_batches}/{len(comment_batches)}")

                        st.session_state.positive_comments, st.session_state.negative_comments, st.session_state.neutral_comments = [], [], []
                        for i, comment in enumerate(st.session_state.all_comments):
                            # Clean up sentiment label, e.g., '1. Positive' -> 'Positive'
                            sentiment = all_sentiments[i].split('. ')[-1].strip().capitalize() 
                            if sentiment == 'Positive': st.session_state.positive_comments.append(comment)
                            elif sentiment == 'Negative': st.session_state.negative_comments.append(comment)
                            else: st.session_state.neutral_comments.append(comment)

                        # STEP 3: Generate Initial Summary
                        model = genai.GenerativeModel('models/gemini-2.5-pro-preview-05-06') # Ensure model is defined for summary
                        comments_text = "\n".join(st.session_state.all_comments)
                        summary_prompt = f"Provide a general summary of what these YouTube comments are about...\n\nHere are the comments:\n---\n{comments_text}"
                        summary_response = model.generate_content(summary_prompt)
                        st.session_state.summary = summary_response.text
                        
                        st.session_state.analysis_complete = True
                    else:
                        st.info("No comments found for this video or comments are disabled.")
                        st.session_state.analysis_complete = False # Reset if no comments
                except Exception as e:
                    st.error(f"An error occurred: {e}")
                    st.session_state.analysis_complete = False # Reset on error
        else:
            st.error("Could not extract a valid Video ID from the URL.")
            st.session_state.analysis_complete = False # Reset on error
    else:
        st.warning("Please enter a YouTube URL.")
        st.session_state.analysis_complete = False # Reset on empty URL

# --- DISPLAY RESULTS ---
if st.session_state.analysis_complete:
    st.success(f"Analysis complete for {len(st.session_state.all_comments)} comments.")
    
    st.markdown('<div class="glass-container">', unsafe_allow_html=True)
    
    st.subheader("Sentiment Analysis Breakdown")
    labels = ['Positive', 'Negative', 'Neutral']
    sizes = [len(st.session_state.positive_comments), len(st.session_state.negative_comments), len(st.session_state.neutral_comments)]
    
    fig = px.pie(values=sizes, names=labels, hole=0.3, color_discrete_sequence=px.colors.sequential.Plasma)
    fig.update_layout(
        title_text='Sentiment Breakdown', 
        title_x=0.5, 
        paper_bgcolor='rgba(0,0,0,0)', 
        plot_bgcolor='rgba(0,0,0,0)', 
        showlegend=False, 
        font=dict(color="white", size=16)
    )
    fig.update_traces(textposition='inside', textinfo='percent+label')
    
    col1, col2 = st.columns([1, 2])
    with col1: st.plotly_chart(fig, use_container_width=True)
    with col2:
        with st.expander("View Individual Comments by Category"):
            tabs = st.tabs([f"Positive ({sizes[0]})", f"Negative ({sizes[1]})", f"Neutral ({sizes[2]})"])
            comment_lists = [st.session_state.positive_comments, st.session_state.negative_comments, st.session_state.neutral_comments]
            for tab, comment_list in zip(tabs, comment_lists):
                with tab:
                    with st.container(height=300):
                        if comment_list:
                            for c in comment_list: st.write(f"- {c}"); st.divider()
                        else:
                            st.info("No comments in this category.")
    st.divider()

    st.subheader("Generative AI Insights")
    st.write("### General Summary")
    st.write(st.session_state.summary)

    st.write("### Ask a Specific Question")
    user_question = st.text_input("Ask anything about the comments:", placeholder="e.g., What are the main complaints or feature requests?", key="user_q_input") # Added a key
    if user_question:
        with st.spinner("Answering your question..."):
            model = genai.GenerativeModel('models/gemini-2.5-pro-preview-05-06')
            comments_text = "\n".join(st.session_state.all_comments)
            question_prompt = f"Based *only* on the provided YouTube comments, answer the question.\nQUESTION: \"{user_question}\"\n\nCOMMENTS:\n---\n{comments_text}"
            question_response = model.generate_content(question_prompt)
            st.write(question_response.text)
    
    st.markdown('</div>', unsafe_allow_html=True) # Close the glass container div