import h5py
import pandas as pd
import os

def save_results(ekf_output_df, flight_data, kite_model, year, month, day, config_data, addition=""):
    # Construct the file name and path
    file_name = f"{kite_model}_{year}-{month}-{day}"
    path = os.path.join("results", kite_model)

    # Create the directory if it doesn't exist
    os.makedirs(path, exist_ok=True)

    # # Save the results DataFrame to a CSV file
    # csv_filename = file_name + "_res" + addition + ".csv"
    # ekf_output_df.to_csv(os.path.join(path, csv_filename), index=False)

    # # Save the flight data DataFrame to a CSV file
    # csv_filename = file_name + "_fd.csv"
    # flight_data.to_csv(os.path.join(path, csv_filename), index=False)

    def create_hdf5_dataset(group, name, series):
        """Create an HDF5 dataset, using string_dtype for object columns."""
        data = series.values
        if data.dtype.kind in ('O', 'U', 'S'):
            group.create_dataset(
                name,
                data=[str(v) for v in data],
                dtype=h5py.string_dtype(),
            )
        else:
            try:
                group.create_dataset(name, data=data)
            except TypeError:
                group.create_dataset(
                    name,
                    data=[str(v) for v in data],
                    dtype=h5py.string_dtype(),
                )

    def sanitize_column_names(df):
        df.columns = df.columns.str.replace(' ', '_') \
                                .str.replace('(', '') \
                                .str.replace(')', '') \
                                .str.replace('/', '_') \
                                .str.replace('°', 'deg')
        return df

    # Sanitize column names
    flight_data = sanitize_column_names(flight_data)
    # Save the DataFrames to an HDF5 file
    hdf5_filename = file_name + addition + ".h5"
    hdf5_path = os.path.join(path, hdf5_filename)
    
    with h5py.File(hdf5_path, 'w') as hf:
        # Save the ekf_output_df DataFrame
        ekf_group = hf.create_group('ekf_output')
        ekf_group.attrs['description'] = 'Extended Kalman Filter output, including system parameters derived from the postrocessing of the EKF state vector with the experimental data.'
        for col in ekf_output_df.columns:
            create_hdf5_dataset(ekf_group, col, ekf_output_df[col])

        # Save the flight_data DataFrame
        flight_group = hf.create_group('flight_data')
        flight_group.attrs['description'] = 'Experimental data collected during the flight test. Offsets are applied to orientation data and tether length.'
        for col in flight_data.columns:
            create_hdf5_dataset(flight_group, col, flight_data[col])
        
        # Save config_data as nested groups
        def save_dict_as_group(group, config_dict):
            for key, value in config_dict.items():
                if isinstance(value, dict):
                    # Recursively save nested dictionary
                    subgroup = group.create_group(key)
                    save_dict_as_group(subgroup, value)
                else:
                    # Save the value as an attribute or dataset
                    if isinstance(value, str):
                        value = value.encode('utf-8')  # Convert strings to bytes
                    group.attrs[key] = value

        config_group = hf.create_group('config_data')
        config_group.attrs['description'] = 'Configuration data used for the simulation and postprocessing.'
        save_dict_as_group(config_group, config_data)




# Example usage
# save_results(ekf_output_df, flight_data, "kite_model_name", 2024, 7, 19)

