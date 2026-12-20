select *from Coffee_Shop_Sales_Clean

ALTER TABLE Coffee_Shop_Sales_Clean
ADD converted_date DATE;

SELECT COLUMN_NAME, DATA_TYPE
FROM INFORMATION_SCHEMA.COLUMNS
WHERE TABLE_NAME = 'Coffee_Shop_Sales_Clean';

select *from Coffee_Shop_Sales_Clean


ALTER TABLE Coffee_Shop_Sales_Clean
DROP COLUMN converted_date;

