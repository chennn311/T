from google_play_scraper import Sort, reviews
import pandas as pd

def scrape_tokopedia_reviews(count=1000):
    print(f"Scraping {count} reviews for Tokopedia...")
    result, continuation_token = reviews(
        'com.tokopedia.tkpd',
        lang='id', # Indonesian
        country='id', # Indonesia
        sort=Sort.NEWEST,
        count=count,
        filter_score_with=None
    )

    df = pd.DataFrame(result)
    # Keep relevant columns
    df = df[['content', 'score', 'at', 'userName']]
    
    output_file = 'tokopedia_reviews.csv'
    df.to_csv(output_file, index=False)
    print(f"Successfully scraped {len(df)} reviews and saved to {output_file}")

if __name__ == "__main__":
    scrape_tokopedia_reviews()
