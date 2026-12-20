
--Analysis by store Location

--Total quatity sold per location 
select store_location ,
sum(cast(transaction_qty as int)) as total_quantity_sold 
from Coffee_Shop_Sales_Clean
GROUP BY store_location
order by total_quantity_sold DESC;

--total sales per location 
SELECT 
    store_location,
    SUM(
        CAST(unit_price AS DECIMAL(10,2)) *
        CAST(transaction_qty AS DECIMAL(10,2))
    ) AS total_sales_per_location

FROM Coffee_Shop_Sales_Clean
GROUP BY store_location;

--Avg sales in May
SELECT 
    AVG(
        CAST(unit_price AS DECIMAL(10,2)) *
        CAST(transaction_qty AS DECIMAL(10,2))
    ) AS Avg_Sales 

FROM Coffee_Shop_Sales_Clean
Where Month(transaction_date)=5;

--sales per days 
SELECT 
    DAY(transaction_date) AS day_of_month,

    SUM(
        CAST(unit_price AS DECIMAL(10,2)) *
        CAST(transaction_qty AS DECIMAL(10,2))
    ) AS total_sales

FROM Coffee_Shop_Sales_Clean

WHERE MONTH(transaction_date) = 5

GROUP BY DAY(transaction_date)

ORDER BY DAY(transaction_date);


--Avg sales 
SELECT 
    DAY(transaction_date) AS day_of_month,

    Avg(
        CAST(unit_price AS DECIMAL(10,2)) *
        CAST(transaction_qty AS DECIMAL(10,2))
    ) AS Avg_Sales 

FROM Coffee_Shop_Sales_Clean

WHERE MONTH(transaction_date) = 5

GROUP BY DAY(transaction_date)

ORDER BY DAY(transaction_date);


--daily analysis 
SELECT 
    day_of_month,
    total_sales,

    CASE 
        WHEN total_sales > avg_sales THEN 'Above Average'
        WHEN total_sales < avg_sales THEN 'Below Average'
        ELSE 'Average'
    END AS sales_status

FROM
(
    SELECT 
        DAY(transaction_date) AS day_of_month,

        SUM(
            CAST(unit_price AS DECIMAL(10,2)) *
            CAST(transaction_qty AS DECIMAL(10,2))
        ) AS total_sales,

        AVG(
            CAST(unit_price AS DECIMAL(10,2)) *
            CAST(transaction_qty AS DECIMAL(10,2))
        ) AS avg_sales

    FROM Coffee_Shop_Sales_Clean

    WHERE MONTH(transaction_date) = 5

    GROUP BY DAY(transaction_date)

) AS sales_data

ORDER BY day_of_month;


--top sales product in each branch 
SELECT 
    store_location,
    product_type,

    SUM(CAST(transaction_qty AS DECIMAL(10,2))) AS total_quantity_sold,

    SUM(
        CAST(transaction_qty AS DECIMAL(10,2)) *
        CAST(unit_price AS DECIMAL(10,2))
    ) AS total_sales

FROM Coffee_Shop_Sales_Clean

GROUP BY 
    store_location,
    product_type

ORDER BY 
    store_location,
    total_quantity_sold DESC;