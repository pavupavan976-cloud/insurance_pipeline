import sys
from awsglue.transforms import *
from awsglue.utils import getResolvedOptions
from pyspark.context import SparkContext
from awsglue.context import GlueContext
from awsglue.job import Job
from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *
from pyspark.sql.window import Window
## @params: [JOB_NAME]
args = getResolvedOptions(sys.argv, ['JOB_NAME'])

sc = SparkContext()
glueContext = GlueContext(sc)
spark = glueContext.spark_session
BRONZE_CUSTOMERS_SCHEMA = StructType([
    StructField("customer_id", StringType(), True),
    StructField("full_name", StringType(), True),
    StructField("dob", StringType(), True),
    StructField("gender", StringType(), True),
    StructField("city", StringType(), True),
    StructField("kyc_status", StringType(), True),
    StructField("_ingested_at", TimestampType(), False),
    StructField("_source_file", StringType(), False),
])

BRONZE_AGENTS_SCHEMA = StructType([
    StructField("agent_id", StringType(), True),
    StructField("agent_name", StringType(), True),
    StructField("branch", StringType(), True),
    StructField("channel", StringType(), True),
    StructField("_ingested_at", TimestampType(), False),
    StructField("_source_file", StringType(), False),
])

BRONZE_PROVIDERS_SCHEMA = StructType([
    StructField("provider_id", StringType(), True),
    StructField("provider_name", StringType(), True),
    StructField("provider_type", StringType(), True),
    StructField("city", StringType(), True),
    StructField("blacklisted", StringType(), True),
    StructField("_ingested_at", TimestampType(), False),
    StructField("_source_file", StringType(), False),
])

BRONZE_POLICIES_SCHEMA = StructType([
    StructField("policy_id", StringType(), True),
    StructField("customer_id", StringType(), True),
    StructField("agent_id", StringType(), True),
    StructField("product", StringType(), True),
    StructField("start_date", StringType(), True),
    StructField("end_date", StringType(), True),
    StructField("sum_insured", StringType(), True),
    StructField("annual_premium", StringType(), True),
    StructField("deductible", StringType(), True),
    StructField("_ingested_at", TimestampType(), False),
    StructField("_source_file", StringType(), False),
])
# Customers (XML is handled separately below)

agents_df = spark.read \
    .format("json") \
    .schema(BRONZE_AGENTS_SCHEMA) \
    .load("s3://data-project12/raw_data/agents.json")


providers_df = spark.read \
    .format("csv") \
    .option("header", True) \
    .schema(BRONZE_PROVIDERS_SCHEMA) \
    .load("s3://data-project12/raw_data/providers.csv")


policies_df = spark.read \
    .format("csv") \
    .option("header", True) \
    .schema(BRONZE_POLICIES_SCHEMA) \
    .load("s3://data-project12/raw_data/policies.csv")


# customer_df = spark.read \
#     .format("xml") \
#     .option("rowTag", "records") \
#     .schema(BRONZE_CUSTOMERS_SCHEMA) \
#     .load("s3://data-project12/raw_data/customers.xml")

# Replace spark.read.format("xml") with:
dyf = glueContext.create_dynamic_frame.from_options(
    connection_type="s3",
    connection_options={"paths": ["s3://data-project12/raw_data/customers.xml"]},
    format="xml",
    format_options={"rowTag": "records"}  # Change "customer" to your repeating XML tag
)

# Convert to a Spark DataFrame if the rest of your script uses DataFrame transformations:
df = dyf.toDF()
    
BRONZE_PATH = "s3://data-project12/bronze/"

# Customers
df.write.mode("overwrite").parquet(
    BRONZE_PATH + "customers/"
)

# Agents
agents_df.write.mode("overwrite").parquet(
    BRONZE_PATH + "agents/"
)

# Providers
providers_df.write.mode("overwrite").parquet(
    BRONZE_PATH + "providers/"
)

# Policies
policies_df.write.mode("overwrite").parquet(
    BRONZE_PATH + "policies/"
)

BRONZE_PATH = "s3://data-project12/bronze/"
SILVER_PATH = "s3://data-project12/silver/"

# --------------------------------
# 1. READ BRONZE DATA
# --------------------------------

customers = spark.read.parquet(BRONZE_PATH + "customers/")
agents = spark.read.parquet(BRONZE_PATH + "agents/")
providers = spark.read.parquet(BRONZE_PATH + "providers/")
policies = spark.read.parquet(BRONZE_PATH + "policies/")


# --------------------------------
# 2. REUSABLE FUNCTIONS
# --------------------------------

def clean_text(df):
    for c in df.columns:
        if dict(df.dtypes)[c] == "string":
            df = df.withColumn(
                c,
                when(trim(col(c)) == "", None)
                .otherwise(trim(col(c)))
            )
    return df


def remove_duplicates(df, key):
    return df.filter(
        col(key).isNotNull()
    ).dropDuplicates([key])

customers.printSchema()
# --------------------------------
# 3. CUSTOMERS CLEANING
# --------------------------------
if "record" in customers.columns:
    customers = (
        customers
        .withColumn("record", explode(col("record")))
        .select(
            "record.*",
            *[c for c in customers.columns if c != "record"]
        )
    )

customers_silver = clean_text(customers)
customers_silver = customers_silver \
    .withColumn(
        "dateofbirth",
        coalesce(
            to_date(col("dob"), "yyyy-MM-dd"),
            to_date(col("dob"), "dd-MM-yyyy")
        )
    ) \
    .withColumn(
        "genderspecify",
        when(
            upper(col("gender")).isin("M", "MALE"),
            "MALE"
        )
        .when(
            upper(col("gender")).isin("F", "FEMALE"),
            "FEMALE"
        )
        .otherwise("UNKNOWN")
    ) \
    .withColumn(
        "kyc_status",
        upper(col("kyc_status"))
    )

customers_silver = remove_duplicates(
    customers_silver,
    "customer_id"
)


# --------------------------------
# 4. AGENTS CLEANING
# --------------------------------

agents_silver = clean_text(agents)

agents_silver = agents_silver \
    .withColumn(
        "agent_name",
        initcap(col("agent_name"))
    ) \
    .withColumn(
        "branch",
        upper(col("branch"))
    ) \
    .withColumn(
        "channel",
        upper(col("channel"))
    )

agents_silver = remove_duplicates(
    agents_silver,
    "agent_id"
)


# --------------------------------
# 5. PROVIDERS CLEANING
# --------------------------------

providers_silver = clean_text(providers)

providers_silver = providers_silver \
    .withColumn(
        "provider_name",
        initcap(col("provider_name"))
    ) \
    .withColumn(
        "provider_type",
        upper(col("provider_type"))
    ) \
    .withColumn(
        "city",
        initcap(col("city"))
    ) \
    .withColumn(
        "blacklisted",
        when(
            lower(col("blacklisted")).isin("true", "yes", "1"),
            True
        )
        .when(
            lower(col("blacklisted")).isin("false", "no", "0"),
            False
        )
        .otherwise(None)
        .cast(BooleanType())
    )

providers_silver = remove_duplicates(
    providers_silver,
    "provider_id"
)


# --------------------------------
# 6. POLICIES CLEANING
# --------------------------------

policies_silver = clean_text(policies)

policies_silver = policies_silver \
    .withColumn(
        "start_date",
        coalesce(
            to_date(col("start_date"), "yyyy-MM-dd"),
            to_date(col("start_date"), "dd-MM-yyyy")
        )
    ) \
    .withColumn(
        "end_date",
        coalesce(
            to_date(col("end_date"), "yyyy-MM-dd"),
            to_date(col("end_date"), "dd-MM-yyyy")
        )
    ) \
    .withColumn(
        "sum_insured",
        regexp_replace(
            col("sum_insured"),
            "[^0-9.-]",
            ""
        ).cast(DecimalType(18, 2))
    ) \
    .withColumn(
        "annual_premium",
        regexp_replace(
            col("annual_premium"),
            "[^0-9.-]",
            ""
        ).cast(DecimalType(18, 2))
    ) \
    .withColumn(
        "deductible",
        regexp_replace(
            col("deductible"),
            "[^0-9.-]",
            ""
        ).cast(DecimalType(18, 2))
    ) \
    .withColumn(
        "product",
        upper(col("product"))
    )

policies_silver = remove_duplicates(
    policies_silver,
    "policy_id"
)


# --------------------------------
# 7. ADD PROCESSING TIMESTAMP
# --------------------------------

customers_silver = customers_silver.withColumn(
    "_silver_processed_at",
    current_timestamp()
)

agents_silver = agents_silver.withColumn(
    "_silver_processed_at",
    current_timestamp()
)

providers_silver = providers_silver.withColumn(
    "_silver_processed_at",
    current_timestamp()
)

policies_silver = policies_silver.withColumn(
    "_silver_processed_at",
    current_timestamp()
)


# --------------------------------
# 8. WRITE SILVER DATA
# --------------------------------

customers_silver.write.mode("overwrite").parquet(
    SILVER_PATH + "customers/"
)

agents_silver.write.mode("overwrite").parquet(
    SILVER_PATH + "agents/"
)

providers_silver.write.mode("overwrite").parquet(
    SILVER_PATH + "providers/"
)

policies_silver.write.mode("overwrite").parquet(
    SILVER_PATH + "policies/"
)


# --------------------------------
# 9. VALIDATE SILVER DATA
# --------------------------------

datasets = {
    "CUSTOMERS": customers_silver,
    "AGENTS": agents_silver,
    "PROVIDERS": providers_silver,
    "POLICIES": policies_silver
}

for name, dataset in datasets.items():

    print("=" * 50)
    print(name)

    print("Total Records:", dataset.count())

    dataset.show(5, truncate=False)

    dataset.printSchema()


print("SILVER LAYER COMPLETED SUCCESSFULLY")
# ==========================================
# 1. INITIALIZE GLUE JOB
# ==========================================

args = getResolvedOptions(sys.argv, ['JOB_NAME'])

sc = SparkContext.getOrCreate()
glueContext = GlueContext(sc)
spark = glueContext.spark_session

job = Job(glueContext)
job.init(args['JOB_NAME'], args)


# ==========================================
# 2. DEFINE S3 PATHS
# ==========================================

SILVER_PATH = "s3://data-project12/silver/"
GOLD_PATH = "s3://data-project12/gold/"


# ==========================================
# 3. READ SILVER DATA
# ==========================================

customers = spark.read.parquet(
    SILVER_PATH + "customers/"
)

agents = spark.read.parquet(
    SILVER_PATH + "agents/"
)

providers = spark.read.parquet(
    SILVER_PATH + "providers/"
)

policies = spark.read.parquet(
    SILVER_PATH + "policies/"
)


# ==========================================
# 4. CREATE GOLD POLICY DETAILS
# ==========================================

p = policies.alias("p")
c = customers.alias("c")
a = agents.alias("a")

policy_details = p.join(
    c,
    col("p.customer_id") == col("c.customer_id"),
    "left"
).join(
    a,
    col("p.agent_id") == col("a.agent_id"),
    "left"
).select(

    col("p.policy_id"),
    col("p.customer_id"),
    col("c.full_name").alias("customer_name"),
    col("c.gender"),
    col("c.dob"),
    col("c.city").alias("customer_city"),
    col("c.kyc_status"),

    col("p.agent_id"),
    col("a.agent_name"),
    col("a.branch"),
    col("a.channel"),

    col("p.product"),
    col("p.start_date"),
    col("p.end_date"),
    col("p.sum_insured"),
    col("p.annual_premium"),
    col("p.deductible")
)

policy_details = policy_details.withColumn(

    "policy_status",

    when(
        col("start_date").isNull() |
        col("end_date").isNull(),
        "UNKNOWN"
    )
    .when(
        col("start_date") > current_date(),
        "UPCOMING"
    )
    .when(
        (col("start_date") <= current_date()) &
        (col("end_date") >= current_date()),
        "ACTIVE"
    )
    .otherwise("EXPIRED")

)

policy_details = policy_details.withColumn(
    "gold_processed_at",
    current_timestamp()
)


# ==========================================
# 5. CUSTOMER SUMMARY
# ==========================================

customer_policy_summary = policies.groupBy(
    "customer_id"
).agg(

    countDistinct("policy_id").alias("total_policies"),

    sum("annual_premium").alias("total_premium"),

    sum("sum_insured").alias("total_sum_insured"),

    avg("annual_premium").alias("average_premium"),

    countDistinct("product").alias("products_owned")

)

customer_summary = customers.join(
    customer_policy_summary,
    "customer_id",
    "left"
)

customer_summary = customer_summary.fillna({

    "total_policies": 0,
    "total_premium": 0,
    "total_sum_insured": 0,
    "products_owned": 0

})

customer_summary = customer_summary.withColumn(
    "gold_processed_at",
    current_timestamp()
)


# ==========================================
# 6. AGENT PERFORMANCE
# ==========================================

agent_policy_summary = policies.groupBy(
    "agent_id"
).agg(

    countDistinct("policy_id").alias("total_policies_sold"),

    sum("annual_premium").alias("total_premium_generated"),

    sum("sum_insured").alias("total_sum_insured"),

    avg("annual_premium").alias("average_premium")

)

agent_performance = agents.join(
    agent_policy_summary,
    "agent_id",
    "left"
)

agent_performance = agent_performance.fillna({

    "total_policies_sold": 0,
    "total_premium_generated": 0,
    "total_sum_insured": 0

})

agent_performance = agent_performance.withColumn(
    "gold_processed_at",
    current_timestamp()
)


# ==========================================
# 7. PRODUCT PERFORMANCE
# ==========================================

product_performance = policies.groupBy(
    "product"
).agg(

    countDistinct("policy_id").alias("total_policies"),

    countDistinct("customer_id").alias("total_customers"),

    sum("annual_premium").alias("total_premium"),

    avg("annual_premium").alias("average_premium"),

    sum("sum_insured").alias("total_sum_insured"),

    avg("sum_insured").alias("average_sum_insured")

)

product_performance = product_performance.withColumn(
    "gold_processed_at",
    current_timestamp()
)


# ==========================================
# 8. PROVIDER SUMMARY
# ==========================================

provider_summary = providers.groupBy(
    "provider_type",
    "city"
).agg(

    countDistinct("provider_id").alias("total_providers"),

    sum(
        when(col("blacklisted") == True, 1)
        .otherwise(0)
    ).alias("blacklisted_providers"),

    sum(
        when(col("blacklisted") == False, 1)
        .otherwise(0)
    ).alias("approved_providers")

)

provider_summary = provider_summary.withColumn(
    "gold_processed_at",
    current_timestamp()
)


# ==========================================
# 9. MONTHLY POLICY PERFORMANCE
# ==========================================

monthly_performance = policies.filter(
    col("start_date").isNotNull()
).withColumn(

    "year",
    year(col("start_date"))

).withColumn(

    "month",
    month(col("start_date"))

).groupBy(

    "year",
    "month"

).agg(

    countDistinct("policy_id").alias("total_policies"),

    countDistinct("customer_id").alias("total_customers"),

    sum("annual_premium").alias("total_premium"),

    avg("annual_premium").alias("average_premium"),

    sum("sum_insured").alias("total_sum_insured")

).withColumn(

    "gold_processed_at",
    current_timestamp()

)


# ==========================================
# 10. WRITE GOLD TABLES TO S3
# ==========================================

gold_tables = {

    "policy_details": policy_details,

    "customer_summary": customer_summary,

    "agent_performance": agent_performance,

    "product_performance": product_performance,

    "provider_summary": provider_summary,

    "monthly_performance": monthly_performance

}

for table_name, dataframe in gold_tables.items():

    output_path = GOLD_PATH + table_name + "/"

    dataframe.write \
        .mode("overwrite") \
        .parquet(output_path)

    print("Successfully written:", table_name)


# ==========================================
# 11. VALIDATE GOLD TABLES
# ==========================================

for table_name, dataframe in gold_tables.items():

    print("=" * 60)

    print("GOLD TABLE:", table_name.upper())

    print("TOTAL RECORDS:", dataframe.count())

    dataframe.show(5, truncate=False)

    dataframe.printSchema()


# ==========================================
# 12. JOB COMPLETION
# ==========================================

print("=" * 60)

print("GOLD LAYER COMPLETED SUCCESSFULLY")

print("GOLD S3 LOCATION:", GOLD_PATH)
    
job = Job(glueContext)
job.init(args['JOB_NAME'], args)
job.commit()