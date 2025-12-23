import pandas as pd

# Assuming binary_encoder, wifi_encoder, alcohol_encoder are sklearn encoders like OneHotEncoder
# For category_encoders, adjust accordingly (they return DataFrames directly)

encoded_train = pd.concat(
    [
        train.drop(
            columns=[
                "GoodForKids",
                "BusinessAcceptsCreditCards",
                "BikeParking",
                "ByAppointmentOnly",
                "WheelechairAccessible",
                "OutdoorSeating",
                "RestaurantsReservations",
                "DogsAllowed",
                "Caters",
                "Alcohol",
                "WiFi",
            ]
        ),
        pd.DataFrame(
            binary_encoder.fit_transform(train[["GoodForKids"]]).toarray(),
            columns=binary_encoder.get_feature_names_out(["GoodForKids"]),
        ),
        pd.DataFrame(
            binary_encoder.fit_transform(
                train[["BusinessAcceptsCreditCards"]]
            ).toarray(),
            columns=binary_encoder.get_feature_names_out(
                ["BusinessAcceptsCreditCards"]
            ),
        ),
        pd.DataFrame(
            binary_encoder.fit_transform(train[["BikeParking"]]).toarray(),
            columns=binary_encoder.get_feature_names_out(["BikeParking"]),
        ),
        pd.DataFrame(
            binary_encoder.fit_transform(train[["ByAppointmentOnly"]]).toarray(),
            columns=binary_encoder.get_feature_names_out(["ByAppointmentOnly"]),
        ),
        pd.DataFrame(
            binary_encoder.fit_transform(train[["WheelechairAccessible"]]).toarray(),
            columns=binary_encoder.get_feature_names_out(["WheelechairAccessible"]),
        ),
        pd.DataFrame(
            binary_encoder.fit_transform(train[["OutdoorSeating"]]).toarray(),
            columns=binary_encoder.get_feature_names_out(["OutdoorSeating"]),
        ),
        pd.DataFrame(
            binary_encoder.fit_transform(train[["RestaurantsReservations"]]).toarray(),
            columns=binary_encoder.get_feature_names_out(["RestaurantsReservations"]),
        ),
        pd.DataFrame(
            binary_encoder.fit_transform(train[["DogsAllowed"]]).toarray(),
            columns=binary_encoder.get_feature_names_out(["DogsAllowed"]),
        ),
        pd.DataFrame(
            binary_encoder.fit_transform(train[["Caters"]]).toarray(),
            columns=binary_encoder.get_feature_names_out(["Caters"]),
        ),
        pd.DataFrame(
            wifi_encoder.fit_transform(train[["WiFi"]]).toarray(),
            columns=wifi_encoder.get_feature_names_out(["WiFi"]),
        ),
        pd.DataFrame(
            alcohol_encoder.fit_transform(train[["Alcohol"]]).toarray(),
            columns=alcohol_encoder.get_feature_names_out(["Alcohol"]),
        ),
    ],
    axis=1,
)

# Note: If encoders are from category_encoders (which return DataFrames), omit .toarray() and pd.DataFrame wrapper
# If using on test data: encoded_test = pd.concat([... encoder.transform(test[["feature"]]).toarray() ...], axis=1)
