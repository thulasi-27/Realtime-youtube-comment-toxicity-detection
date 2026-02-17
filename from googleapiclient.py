from googleapiclient.discovery import build
import pandas as pd

# 🔑 Paste your API key here
API_KEY = "YOUR_API_KEY_HERE"

youtube = build('youtube', 'v3', developerKey=API_KEY)

def get_comments(video_id, max_comments=100):
    comments = []
    
    request = youtube.commentThreads().list(
        part="snippet",
        videoId=video_id,
        maxResults=100,
        textFormat="plainText"
    )

    response = request.execute()

    while request and len(comments) < max_comments:
        for item in response['items']:
            comment = item['snippet']['topLevelComment']['snippet']['textDisplay']
            comments.append(comment)

        if 'nextPageToken' in response:
            request = youtube.commentThreads().list(
                part="snippet",
                videoId=video_id,
                pageToken=response['nextPageToken'],
                maxResults=100,
                textFormat="plainText"
            )
            response = request.execute()
        else:
            break

    return comments


video_id = "dQw4w9WgXcQ"  # Replace with any YouTube video ID
comments = get_comments(video_id, max_comments=50)

df = pd.DataFrame(comments, columns=["Comment"])
df.to_csv("youtube_comments.csv", index=False)

print("Comments collected and saved!")
print(df.head())
