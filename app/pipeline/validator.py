import re

class DocumentValidator:
    REQUIRED_FIELDS = [
        "document_type",
        "cin_number",
        "first_name",
        "last_name",
        "date_of_birth",
        "place_of_birth",
        "nationality",
        "gender",
        "expiry_date",
    ]
    def validate(self, data: dict):
        if not isinstance(data, dict):
            return {
                "valid": False,
                "data": self._empty_result(),
                "errors": ["Invalid JSON result"],
            }
        result = {}
        for field in self.REQUIRED_FIELDS:
            value = data.get(field)
            if isinstance(value, str):
                value = value.strip()
                if value == "":
                    value = None
            result[field] = value
        errors = []
        cin = result.get("cin_number")
        if cin is not None:
            cin = str(cin).strip()
            # Tunisian CIN = normally 8 digits
            if not re.fullmatch(r"\d{8}", cin):
                errors.append(
                    f"Invalid CIN number: {cin}"
                )
            else:
                result["cin_number"] = cin
        dob = result.get("date_of_birth")
        if dob is not None and len(str(dob)) < 4:
            errors.append(
               "Invalid date_of_birth"
            )
        document_type = result.get("document_type")
        if document_type is None:
            errors.append(
                "Document type not detected"
            )
        return {
            "valid": len(errors) == 0,
            "data": result,
            "errors": errors,
        }
    def _empty_result(self):
        return {
            field: None
            for field in self.REQUIRED_FIELDS
        }