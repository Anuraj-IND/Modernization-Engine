from phase3.transformers.java_modernizer import JavaModernizer

src_positive = b"""
package com.test;
import lombok.Data;
@Data
public class Employee {
    private static final long serialVersionUID = 1L;
    private String id;
    private String name;

    public Employee(String id, String name) {
        if (id == null) throw new IllegalArgumentException();
        this.id = id;
        this.name = name;
    }

    public String getId() {
        return id;
    }

    public String getName() {
        return name;
    }
}
"""

src_negative = b"""
package com.test;

public class Employee extends BaseEntity {
    private String id;

    public String getId() {
        return id;
    }
}
"""

def test():
    modernizer = JavaModernizer(repo_root=".", target_java=21)
    
    print("=== POSITIVE TEST ===")
    res_pos = modernizer.transform(src_positive)
    print(res_pos.transformed_source.decode('utf-8'))
    
    print("=== NEGATIVE TEST ===")
    res_neg = modernizer.transform(src_negative)
    print(res_neg.transformed_source.decode('utf-8'))
    print("Matched origin?", res_neg.transformed_source == src_negative)

if __name__ == "__main__":
    test()
