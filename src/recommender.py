from pyspark.sql import SparkSession
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator


def main():
    # 1. Start Spark session
    spark = SparkSession.builder \
        .appName("MovieRecommender") \
        .config("spark.driver.memory", "4g") \
        .config("spark.executor.memory", "4g") \
        .getOrCreate()

    # 2. Load datasets (adjust path if needed)
    ratings = spark.read.csv("../data/ratings.csv", header=True, inferSchema=True)
    movies = spark.read.csv("../data/movies.csv", header=True, inferSchema=True)

    # 3. Select useful columns
    ratings = ratings.select("userId", "movieId", "rating")
    movies = movies.select("movieId", "title")

    # 4. Split train/test
    train, test = ratings.randomSplit([0.8, 0.2], seed=42)

    # 5. ALS Model
    als = ALS(
        maxIter=10,
        regParam=0.1,
        userCol="userId",
        itemCol="movieId",
        ratingCol="rating",
        coldStartStrategy="drop"
    )

    model = als.fit(train)

    # 6. Evaluate
    predictions = model.transform(test)
    evaluator = RegressionEvaluator(
        metricName="rmse",
        labelCol="rating",
        predictionCol="prediction"
    )
    rmse = evaluator.evaluate(predictions)
    print(f"Root-mean-square error (RMSE): {rmse:.4f}")

    # 7. Recommend top-5 movies for a given user
    user_id = 1
    user_df = ratings.filter(ratings.userId == user_id).select("userId").distinct()
    recommendations = model.recommendForUserSubset(user_df, 5)

    print(f"\nTop 5 movie recommendations for user {user_id}:")
    recs = recommendations.collect()[0].recommendations
    for rec in recs:
        movie_title = movies.filter(movies.movieId == rec.movieId).collect()[0].title
        print(f"- {movie_title} (Predicted rating: {rec.rating:.2f})")

    # 8. Stop Spark session
    spark.stop()


if __name__ == "__main__":
    main()
