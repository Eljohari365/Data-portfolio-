
--Total sales in may 
SELECT
    SUM(
        CAST(unit_price AS DECIMAL(10,2)) *
        CAST(transaction_qty AS INT)
    ) AS Total_Sales
FROM Coffee_Shop_Sales_Clean
where MONTH(transaction_date) = 5  --


--Month-over-Month (MoM) Increase Percentage
SELECT
    MONTH(transaction_date) AS month, --Month 

    ROUND(
        SUM(CAST(unit_price AS DECIMAL(10,2)) * CAST(transaction_qty AS INT)), --Total sales column
        2
    ) AS Total_Sales,

    ROUND(
        (
            SUM(CAST(unit_price AS DECIMAL(10,2)) * CAST(transaction_qty AS INT))
            -
            LAG(
                SUM(CAST(unit_price AS DECIMAL(10,2)) * CAST(transaction_qty AS INT)),
                1
            ) OVER (ORDER BY MONTH(transaction_date))
        ) * 100.0
        /
        NULLIF(
            LAG(
                SUM(CAST(unit_price AS DECIMAL(10,2)) * CAST(transaction_qty AS INT)),
                1
            ) OVER (ORDER BY MONTH(transaction_date)),
            0
        ),
        2
    ) AS mom_increase_percentage

FROM Coffee_Shop_Sales_Clean


GROUP BY MONTH(transaction_date)

ORDER BY MONTH(transaction_date);


--Total trancsactions in march  
select count(transaction_qty) as total_orders from Coffee_Shop_Sales_Clean
where month(transaction_date)=3

--Total orders - MOM DIFFERENCE AND MOM GROWTH 
SELECT
    MONTH(transaction_date) AS month,

    COUNT(transaction_id) AS total_orders,

    ROUND(
        (
            COUNT(transaction_id) -
            LAG(COUNT(transaction_id), 1)
            OVER (ORDER BY MONTH(transaction_date))
        ) * 100.0
        /
        NULLIF(
            LAG(COUNT(transaction_id), 1)
            OVER (ORDER BY MONTH(transaction_date)),
            0
        ),
        2
    ) AS mom_increase_percentage

FROM Coffee_Shop_Sales_Clean

GROUP BY MONTH(transaction_date)

ORDER BY MONTH(transaction_date);

--Total Quantity sold in may 
select sum(cast(transaction_qty as int )) as Total_quantity_sold
from Coffee_Shop_Sales_Clean
where MONTH(transaction_date)=5


--This SQL query analyzes the coffee shop's sales performance during May by calculating three key performance indicators (KPIs)
SELECT
    SUM(
        CAST(transaction_qty AS INT) *
        CAST(unit_price AS DECIMAL(10,2))
    ) AS total_sales,

    SUM(CAST(transaction_qty AS INT)) AS total_quantity_sold,

    COUNT(transaction_id) AS Total_orders

FROM Coffee_Shop_Sales_Clean

where MONTH(transaction_date)=5;

