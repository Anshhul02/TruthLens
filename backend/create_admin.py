import asyncio
import getpass

from backend.database import users_collection
from backend.utils.auth import hash_password


async def fix_admin():

    email = input("Admin email: ").strip().lower()

    password = getpass.getpass(
        "New admin password: "
    )

    user = await users_collection.find_one({
        "email": email
    })

    if not user:
        print("Admin/user not found.")
        return

    password_hash = hash_password(password)

    await users_collection.update_one(
        {
            "email": email
        },
        {
            "$set": {
                "password": password_hash,
                "role": "admin"
            },
            "$unset": {
                "password_hash": ""
            }
        }
    )

    print()
    print("Admin account fixed successfully.")
    print(f"Email: {email}")
    print("Role: admin")


if __name__ == "__main__":
    asyncio.run(fix_admin())